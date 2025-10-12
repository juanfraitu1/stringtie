#!/usr/bin/env python3
"""
longtie_hybrid.py — High-sensitivity, high-precision long-read transcript assembler.

This script merges the diagnostic-heavy prototype and the production tuned
network-flow assembler to deliver both StringTie-style sensitivity and the
precision heuristics tuned for PacBio Iso-Seq alignments.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict, namedtuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.update(
    {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
)


def _log(msg: str) -> None:
    sys.stderr.write(f"[{time.strftime('%b %d %I:%M:%S %p')}] {msg}\n")
    sys.stderr.flush()


try:
    import pysam  # type: ignore
    import numpy as np  # type: ignore
except ImportError:
    _log("ERROR: `pysam` and `numpy` are required. Please install them.")
    sys.exit(1)


Exon = namedtuple("Exon", ["start", "end"])


def exon_len(exon: Exon) -> int:
    return max(0, exon.end - exon.start)


def merge_and_clean_exons(exons: Sequence[Exon], min_exon_len: int) -> List[Exon]:
    if not exons:
        return []
    exons = sorted(exons)
    merged = [exons[0]]
    for cur in exons[1:]:
        last = merged[-1]
        if cur.start <= last.end:
            merged[-1] = Exon(last.start, max(last.end, cur.end))
        else:
            merged.append(cur)
    cleaned = [e for e in merged if exon_len(e) >= min_exon_len]
    out: List[Exon] = []
    for e in cleaned:
        if not out or e.start >= out[-1].end:
            out.append(e)
        else:
            out[-1] = Exon(out[-1].start, max(out[-1].end, e.end))
    return out


def too_noisy(aln, max_softclip_fraction: float, max_nm_per_kb: float, min_aligned_ref_bases: int) -> bool:
    ref_span = sclip = hclip = 0
    for op, ln in (aln.cigartuples or []):
        if op in {0, 2, 3, 7, 8}:
            ref_span += ln
        elif op == 4:
            sclip += ln
        elif op == 5:
            hclip += ln
    if ref_span < min_aligned_ref_bases:
        return True
    qlen = sclip + hclip + (aln.query_alignment_length or 0)
    if qlen > 0 and (sclip + hclip) / qlen > max_softclip_fraction:
        return True
    try:
        nm = aln.get_tag("NM")
        if ref_span > 0 and (1000.0 * nm / ref_span) > max_nm_per_kb:
            return True
    except KeyError:
        pass
    return False


def strand_from_tags(aln) -> str:
    try:
        s = aln.get_tag("XS")
        if s in {"+", "-"}:
            return s
    except KeyError:
        pass
    return "-" if aln.is_reverse else "+"


def parse_cigar_simple(aln) -> Tuple[List[Exon], List[Tuple[int, int]]]:
    ref_pos = aln.reference_start
    exons: List[Exon] = []
    junctions: List[Tuple[int, int]] = []
    block_start: Optional[int] = None
    for op, ln in (aln.cigartuples or []):
        if op in {0, 2, 7, 8}:
            if block_start is None:
                block_start = ref_pos
            ref_pos += ln
        elif op == 3:
            if block_start is not None:
                exons.append(Exon(block_start, ref_pos))
            junctions.append((ref_pos, ref_pos + ln))
            ref_pos += ln
            block_start = None
    if block_start is not None:
        exons.append(Exon(block_start, ref_pos))
    return exons, junctions


def parse_cigar_with_anchors(aln, min_anchor_len: int) -> Tuple[List[Exon], List[Tuple[int, int]]]:
    ref_pos = aln.reference_start
    exons: List[Exon] = []
    junctions: List[Tuple[int, int]] = []
    block_start: Optional[int] = None
    cig = aln.cigartuples or []
    for i, (op, ln) in enumerate(cig):
        if op in {0, 2, 7, 8}:
            if block_start is None:
                block_start = ref_pos
            ref_pos += ln
        elif op == 3:
            if block_start is not None:
                exons.append(Exon(block_start, ref_pos))
            left_anchor = cig[i - 1][1] if i > 0 and cig[i - 1][0] in {0, 7, 8} else 0
            right_anchor = cig[i + 1][1] if i < len(cig) - 1 and cig[i + 1][0] in {0, 7, 8} else 0
            if left_anchor >= min_anchor_len and right_anchor >= min_anchor_len:
                junctions.append((ref_pos, ref_pos + ln))
            ref_pos += ln
            block_start = None
    if block_start is not None:
        exons.append(Exon(block_start, ref_pos))
    return exons, junctions


def get_read_weight(aln) -> float:
    try:
        nh = aln.get_tag("NH")
        if nh > 1:
            return 1.0 / float(nh)
    except KeyError:
        pass
    return 1.0


def _rc(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def correct_junctions_with_consensus(
    exons: Sequence[Exon],
    donor_counts: Counter,
    acceptor_counts: Counter,
    chrom: str,
    strand: str,
    fasta: Optional[pysam.FastaFile],
    window: int,
    motif_bonus: float,
) -> List[Exon]:
    if window <= 0 or len(exons) <= 1:
        return list(exons)
    exs = list(exons)

    def get_score(is_donor: bool, pos: int) -> float:
        counts = donor_counts if is_donor else acceptor_counts
        base = counts.get(pos, 0.0)
        if motif_bonus <= 0 or fasta is None:
            return base
        try:
            if is_donor:
                seq = fasta.fetch(chrom, pos, pos + 2).upper()
                if strand == "-":
                    seq = _rc(seq)
                if seq in {"GT", "GC", "AT"}:
                    base += motif_bonus
            else:
                seq = fasta.fetch(chrom, pos - 2, pos).upper()
                if strand == "-":
                    seq = _rc(seq)
                if seq in {"AG", "AC"}:
                    base += motif_bonus
        except Exception:
            pass
        return base

    for i in range(len(exs) - 1):
        donor = exs[i].end
        acceptor = exs[i + 1].start
        best_d, best_d_score = donor, get_score(True, donor)
        for dd in range(donor - window, donor + window + 1):
            score = get_score(True, dd)
            if score > best_d_score:
                best_d, best_d_score = dd, score
        best_a, best_a_score = acceptor, get_score(False, acceptor)
        for aa in range(acceptor - window, acceptor + window + 1):
            score = get_score(False, aa)
            if score > best_a_score:
                best_a, best_a_score = aa, score
        exs[i] = Exon(exs[i].start, best_d)
        exs[i + 1] = Exon(best_a, exs[i + 1].end)
        if exs[i].end > exs[i + 1].start:
            exs[i], exs[i + 1] = exons[i], exons[i + 1]
    return exs


class GraphNode:
    __slots__ = ("start", "end", "node_id", "cov", "children", "parents", "child_flows", "parent_flows")

    def __init__(self, start: int, end: int, node_id: int) -> None:
        self.start = start
        self.end = end
        self.node_id = node_id
        self.cov = 0.0
        self.children: List[int] = []
        self.parents: List[int] = []
        self.child_flows: Dict[int, float] = defaultdict(float)
        self.parent_flows: Dict[int, float] = defaultdict(float)


class SpliceGraph:
    def __init__(self) -> None:
        self.nodes: List[GraphNode] = []
        self.node_lookup: Dict[Tuple[int, int], int] = {}
        self.strand_map: Dict[int, str] = {}

    def get_or_create_node(self, start: int, end: int) -> int:
        key = (start, end)
        if key in self.node_lookup:
            return self.node_lookup[key]
        node_id = len(self.nodes)
        self.nodes.append(GraphNode(start, end, node_id))
        self.node_lookup[key] = node_id
        return node_id

    def add_read_path(self, exons: Sequence[Exon], strand: str, weight: float) -> None:
        if not exons:
            return
        node_ids = [self.get_or_create_node(ex.start, ex.end) for ex in exons]
        for nid in node_ids:
            self.nodes[nid].cov += weight
            self.strand_map[nid] = strand
        for i in range(len(node_ids) - 1):
            parent_id, child_id = node_ids[i], node_ids[i + 1]
            parent, child = self.nodes[parent_id], self.nodes[child_id]
            if child_id not in parent.children:
                parent.children.append(child_id)
                child.parents.append(parent_id)
            parent.child_flows[child_id] += weight
            child.parent_flows[parent_id] += weight

    def find_source_sink_nodes(self) -> Tuple[List[int], List[int]]:
        return [n.node_id for n in self.nodes if not n.parents], [n.node_id for n in self.nodes if not n.children]

    def extract_max_flow_path(self, sources: Sequence[int], sinks: Sequence[int], min_flow: float) -> Tuple[Optional[List[int]], float]:
        if not sources or not sinks:
            return None, 0.0
        best_source = max(sources, key=lambda sid: sum(self.nodes[sid].child_flows.values()), default=None)
        if best_source is None:
            return None, 0.0
        if sum(self.nodes[best_source].child_flows.values()) < min_flow:
            return None, 0.0
        path = [best_source]
        path_flow = float("inf")
        current = best_source
        while current not in sinks:
            node = self.nodes[current]
            if not node.children:
                break
            best_child = max(node.child_flows, key=node.child_flows.get, default=None)
            if best_child is None:
                break
            if node.child_flows[best_child] < 1e-6:
                break
            path.append(best_child)
            path_flow = min(path_flow, node.child_flows[best_child])
            current = best_child
        if current not in sinks:
            return None, 0.0
        return path, path_flow

    def subtract_flow(self, path: Sequence[int], flow: float) -> None:
        for i in range(len(path) - 1):
            parent_id, child_id = path[i], path[i + 1]
            self.nodes[parent_id].child_flows[child_id] -= flow
            self.nodes[child_id].parent_flows[parent_id] -= flow

    def path_to_exons(self, path: Sequence[int]) -> List[Exon]:
        return [Exon(self.nodes[nid].start, self.nodes[nid].end) for nid in path]

    def get_strand(self, node_id: int) -> str:
        return self.strand_map.get(node_id, '.')


def network_flow_assembly(graph: SpliceGraph, min_flow: float, max_transcripts: int) -> List[Dict[str, object]]:
    sources, sinks = graph.find_source_sink_nodes()
    if not sources or not sinks:
        return []
    transcripts: List[Dict[str, object]] = []
    for _ in range(max_transcripts):
        path, flow = graph.extract_max_flow_path(sources, sinks, min_flow)
        if path is None or flow < min_flow:
            break
        exons = graph.path_to_exons(path)
        if not exons:
            break
        transcripts.append({"exons": exons, "strand": graph.get_strand(path[0]), "flow": flow})
        graph.subtract_flow(path, flow)
    return transcripts


def _find_best_terminal(boundary_pos: int, votes: Counter, is_start: bool, search_radius: int, bandwidth: float) -> int:
    if not votes:
        return boundary_pos
    best_pos = boundary_pos
    max_density = -1.0
    if bandwidth <= 0:
        return max(votes, key=votes.get, default=boundary_pos)
    search_min = boundary_pos - search_radius if is_start else boundary_pos
    search_max = boundary_pos if is_start else boundary_pos + search_radius
    relevant = {p: w for p, w in votes.items() if search_min - 3 * bandwidth < p < search_max + 3 * bandwidth}
    if not relevant:
        return best_pos
    inv_norm = 1.0 / (math.sqrt(2 * math.pi) * bandwidth)
    two_bw_sq = 2 * bandwidth ** 2
    for pos in sorted(relevant):
        if not (search_min <= pos <= search_max):
            continue
        density = sum(w * inv_norm * math.exp(-((pos - vp) ** 2) / two_bw_sq) for vp, w in relevant.items())
        if density > max_density:
            max_density = density
            best_pos = pos
    return best_pos


class SpliceBundle:
    def __init__(self, chrom: str, start: int, end: int) -> None:
        self.chrom = chrom
        self.start = start
        self.end = end
        self.left_votes: Counter = Counter()
        self.right_votes: Counter = Counter()
        self.splice_graph = SpliceGraph()
        self.single_exon_reads: List[Dict[str, object]] = []

    def add_read(
        self,
        exons: Sequence[Exon],
        juncs: Sequence[Tuple[int, int]],
        strand: str,
        weight: float,
        min_single_exon_len: int,
    ) -> None:
        if not exons:
            return
        if juncs:
            self.left_votes[exons[0].start] += weight
            self.right_votes[exons[-1].end] += weight
            self.splice_graph.add_read_path(exons, strand, weight)
        else:
            ex = exons[0]
            if exon_len(ex) >= min_single_exon_len:
                self.left_votes[ex.start] += weight
                self.right_votes[ex.end] += weight
                self.single_exon_reads.append({"exons": [ex], "strand": strand, "weight": weight})


def build_coverage_array(
    bam: pysam.AlignmentFile, chrom: str, start: int, end: int, min_mapq: int
) -> Tuple[Optional[np.ndarray], int]:
    if end <= start:
        return None, 0
    cov = np.zeros(end - start, dtype=np.uint16)
    try:
        for pcol in bam.pileup(
            chrom,
            start,
            end,
            stepper="all",
            truncate=True,
            min_mapping_quality=min_mapq,
        ):
            if start <= pcol.pos < end:
                cov[pcol.pos - start] = pcol.nsegments
    except ValueError:
        return None, 0
    return cov, start


def get_transcript_coverage_cv(exons: Sequence[Exon], cov_array: Optional[np.ndarray], cov_offset: int) -> float:
    if cov_array is None:
        return 0.0
    try:
        exonic_cov = np.concatenate(
            [cov_array[max(0, ex.start - cov_offset) : min(len(cov_array), ex.end - cov_offset)] for ex in exons]
        )
    except (ValueError, IndexError):
        return 10.0
    if exonic_cov.size < 10:
        return 0.0
    mean_cov = float(np.mean(exonic_cov))
    if mean_cov < 1.0:
        return 10.0
    return float(np.std(exonic_cov) / mean_cov)


def refine_terminals_for_transcript(t: Dict[str, object], left_votes: Counter, right_votes: Counter, args) -> None:
    if not t.get("exons"):
        return
    exons: List[Exon] = t["exons"]  # type: ignore[assignment]
    start_anchor = exons[0].end if len(exons) > 1 else exons[0].start
    end_anchor = exons[-1].start if len(exons) > 1 else exons[-1].end
    refined_start = _find_best_terminal(
        start_anchor, left_votes, True, args.terminal_search_radius, args.terminal_kde_bandwidth
    )
    if refined_start < exons[0].end:
        exons[0] = Exon(refined_start, exons[0].end)
    refined_end = _find_best_terminal(
        end_anchor, right_votes, False, args.terminal_search_radius, args.terminal_kde_bandwidth
    )
    if refined_end > exons[-1].start:
        exons[-1] = Exon(exons[-1].start, refined_end)


def tpm_fpkm(flow: float, exon_bp: int, total_flow: float) -> Tuple[float, float]:
    if exon_bp == 0 or total_flow == 0:
        return 0.0, 0.0
    rpk = flow / (exon_bp / 1000.0)
    fpkm = rpk / (total_flow / 1e6)
    return rpk, fpkm


def records_to_gtf_lines(records: Sequence[Dict[str, object]]) -> List[str]:
    lines: List[str] = []
    for r in records:
        attrs = "; ".join([f'{k} "{v}"' for k, v in r["attrs"].items()]) + ";"
        lines.append(
            "\t".join(
                map(str, [r["chrom"], "longtie", r["feature"], r["start"], r["end"], ".", r["strand"], ".", attrs])
            )
        )
    return lines


def collapse_duplicates(cands: Sequence[Dict[str, object]], tol_bp: int) -> List[Dict[str, object]]:
    if tol_bp <= 0:
        return list(cands)

    def intron_key(exons: List[Exon]) -> Tuple[Tuple[int, int], ...]:
        if len(exons) <= 1:
            return tuple()
        return tuple((exons[i].end, exons[i + 1].start) for i in range(len(exons) - 1))

    buckets: Dict[Tuple[str, Tuple[Tuple[int, int], ...]], List[Dict[str, object]]] = defaultdict(list)
    for t in cands:
        ex = t.get("exons")
        if not ex:
            continue
        ex_list: List[Exon] = ex  # type: ignore[assignment]
        buckets[(t.get("strand", "."), intron_key(ex_list))].append(t)

    out: List[Dict[str, object]] = []
    for bucket in buckets.values():
        sub: Dict[Tuple[int, int], List[Dict[str, object]]] = defaultdict(list)
        for t in bucket:
            ex_list: List[Exon] = t["exons"]  # type: ignore[assignment]
            key = (round(ex_list[0].start / tol_bp), round(ex_list[-1].end / tol_bp))
            sub[key].append(t)
        for sb in sub.values():
            out.append(max(sb, key=lambda x: x.get("flow", 0.0)))
    return out


_bundle_re = re.compile(r">bundle\s+(\S+):(\d+)-(\d+)\s+\[")


def parse_stringtie_bundles(log_path: str) -> List[Tuple[str, int, int]]:
    bundles: List[Tuple[str, int, int]] = []
    with open(log_path, "r") as fh:
        for line in fh:
            m = _bundle_re.search(line)
            if m:
                chrom, start, end = m.group(1), int(m.group(2)), int(m.group(3))
                bundles.append((chrom, start, end))
    return bundles


def parse_gtf(gtf_path: str) -> Dict[str, List[Dict[str, object]]]:
    transcripts: Dict[str, Dict[str, object]] = {}
    chrom_index: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    with open(gtf_path, "r") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            chrom, feature, start, end, strand, attrs = cols[0], cols[2], int(cols[3]), int(cols[4]), cols[6], cols[8]
            tid = gid = None
            for field in attrs.split(";"):
                field = field.strip()
                if not field:
                    continue
                if field.startswith("transcript_id"):
                    tid = field.split(" ", 1)[1].strip().strip('"')
                elif field.startswith("gene_id"):
                    gid = field.split(" ", 1)[1].strip().strip('"')
            if not tid:
                continue
            if tid not in transcripts:
                transcripts[tid] = {
                    "tid": tid,
                    "gid": gid,
                    "chrom": chrom,
                    "strand": strand,
                    "exons": [],
                    "start": start,
                    "end": end,
                }
            if feature == "transcript":
                transcripts[tid]["start"] = min(transcripts[tid]["start"], start)
                transcripts[tid]["end"] = max(transcripts[tid]["end"], end)
            elif feature == "exon":
                transcripts[tid]["exons"].append((start, end))
                transcripts[tid]["start"] = min(transcripts[tid]["start"], start)
                transcripts[tid]["end"] = max(transcripts[tid]["end"], end)
    for tx in transcripts.values():
        tx["exons"].sort()
        chrom_index[tx["chrom"]].append(tx)
    for chrom in chrom_index:
        chrom_index[chrom].sort(key=lambda t: (t["start"], t["end"]))
    return chrom_index


def per_bundle_ref_subset(ref_index: Dict[str, List[Dict[str, object]]], chrom: str, start: int, end: int) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for tx in ref_index.get(chrom, []):
        if tx["end"] < start or tx["start"] > end:
            continue
        out.append(tx)
    return out


def _tx_introns(exons: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    if len(exons) <= 1:
        return tuple()
    return tuple((exons[i][1], exons[i + 1][0]) for i in range(len(exons) - 1))


def cmp_exon_intron_sets(ours: Sequence[Dict[str, object]], refs: Sequence[Dict[str, object]]) -> Dict[str, int]:
    ours_ex: set = set()
    ours_in: set = set()
    for t in ours:
        exons: List[Exon] = t.get("exons", [])  # type: ignore[assignment]
        ours_ex.update((ex.start + 1, ex.end) for ex in exons)
        ours_in.update(_tx_introns([(ex.start + 1, ex.end) for ex in exons]))
    refs_ex: set = set()
    refs_in: set = set()
    for r in refs:
        exons = tuple(sorted(r.get("exons", [])))
        refs_ex.update(exons)
        refs_in.update(_tx_introns(exons))
    return {
        "ex_tp": len(ours_ex & refs_ex),
        "ex_p": len(ours_ex),
        "ex_r": len(refs_ex),
        "in_tp": len(ours_in & refs_in),
        "in_p": len(ours_in),
        "in_r": len(refs_in),
    }


def safe_fetch(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    attempts: int = 3,
    sleep: float = 0.25,
) -> Iterable:
    for i in range(attempts):
        try:
            yield from bam.fetch(chrom, start, end)
            return
        except Exception as exc:
            if i == attempts - 1:
                _log(f"[fetch-failed] {chrom}:{start}-{end} {exc}")
            else:
                time.sleep(sleep * (2 ** i))


def bundle_intervals(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    max_gap: int,
    min_mapq: int,
    include_supp: bool,
    include_secondary: bool,
) -> List[Tuple[int, int]]:
    starts: List[int] = []
    ends: List[int] = []
    for aln in safe_fetch(bam, chrom, start, end):
        if aln.is_unmapped or aln.is_qcfail:
            continue
        if aln.is_secondary and not include_secondary:
            continue
        if aln.is_supplementary and not include_supp:
            continue
        if aln.mapping_quality < min_mapq:
            continue
        if aln.reference_start is None or aln.reference_end is None:
            continue
        starts.append(aln.reference_start)
        ends.append(aln.reference_end)
    if not starts:
        return []
    order = np.argsort(starts)
    starts = list(np.array(starts)[order])
    ends = list(np.array(ends)[order])
    bundles: List[Tuple[int, int]] = []
    cs, ce = starts[0], ends[0]
    for s, e in zip(starts[1:], ends[1:]):
        if s < ce + max_gap:
            ce = max(ce, e)
        else:
            bundles.append((cs, ce))
            cs, ce = s, e
    bundles.append((cs, ce))
    return bundles


def validate_transcript_structure(exons: Sequence[Exon], args) -> bool:
    if not exons:
        return False
    if len(exons) > 1:
        for i in range(len(exons) - 1):
            intron_len = exons[i + 1].start - exons[i].end
            if intron_len < args.min_intron_len:
                return False
    if len(exons) > 2:
        for i in range(1, len(exons) - 1):
            if exon_len(exons[i]) < args.min_internal_exon_len:
                return False
    if exon_len(exons[0]) < args.min_terminal_exon_len:
        return False
    if exon_len(exons[-1]) < args.min_terminal_exon_len:
        return False
    return True


def assemble_from_transfrags(
    raw_transfrags: Sequence[Transfrag],
    donor_counts: Counter,
    acceptor_counts: Counter,
    chrom: str,
    args,
    fasta: Optional[pysam.FastaFile],
) -> Tuple[List[Dict[str, object]], Counter]:
    fstats: Counter = Counter()
    if not raw_transfrags:
        return [], fstats

    candidates: List[Dict[str, object]] = []
    groups: List[List[Transfrag]] = []
    for tf in raw_transfrags:
        if len(tf.exons) > 1:
            corrected = correct_junctions_with_consensus(
                tf.exons,
                donor_counts,
                acceptor_counts,
                chrom,
                tf.strand,
                fasta,
                window=args.junction_consensus_window,
                motif_bonus=args.consensus_motif_bonus,
            )
            tf.exons = merge_and_clean_exons(corrected, 1)
        else:
            tf.exons = merge_and_clean_exons(tf.exons, 1)

        placed = False
        for group in groups:
            if group[0].is_compatible(tf):
                group[0].merge_with(tf)
                group.append(tf)
                placed = True
                break
        if not placed:
            groups.append([tf])

    for group in groups:
        rep = group[0]
        total_weight = sum(tf.weight for tf in group)
        exon_bp = sum(exon_len(ex) for ex in rep.exons)
        if exon_bp == 0:
            fstats["structure"] += 1
            continue
        if total_weight < args.min_transfrag_weight and not args.emit_all:
            fstats["min_weight"] += 1
            continue
        avg_cov = total_weight * 1000.0 / exon_bp
        min_cov = args.min_avg_cov_single if len(rep.exons) == 1 else args.min_avg_cov_multi
        if avg_cov < min_cov and not args.emit_all:
            fstats["avg_cov"] += 1
            continue
        if not validate_transcript_structure(rep.exons, args) and not args.emit_all:
            fstats["structure"] += 1
            continue
        candidates.append(
            {
                "exons": list(rep.exons),
                "strand": rep.strand,
                "flow": total_weight,
                "support": len(group),
                "source": "transfrag",
            }
        )

    if not candidates:
        return [], fstats

    if args.isofrac > 0 and not args.emit_all:
        max_flow = max(t["flow"] for t in candidates)
        cutoff = max_flow * args.isofrac
        kept = [t for t in candidates if t["flow"] >= cutoff]
        fstats["iso_frac"] += len(candidates) - len(kept)
        candidates = kept

    return candidates, fstats


def assemble_from_flow(
    bundle: SpliceBundle,
    args,
    donor_counts: Counter,
    acceptor_counts: Counter,
    chrom: str,
    fasta: Optional[pysam.FastaFile],
    cov_array: Optional[np.ndarray],
    cov_offset: int,
) -> Tuple[List[Dict[str, object]], Counter]:
    fstats: Counter = Counter()
    candidates: List[Dict[str, object]] = []

    min_flow = args.min_multi_exon_flow if not args.emit_all else 0.0
    if bundle.splice_graph.nodes:
        paths = network_flow_assembly(bundle.splice_graph, min_flow, args.max_flow_paths)
        for t in paths:
            candidates.append({**t, "source": "flow"})
        fstats["flow_paths"] = len(paths)

    if args.allow_single_exon and bundle.single_exon_reads:
        groups: Dict[Tuple[str, int, int], List[Dict[str, object]]] = defaultdict(list)
        for read in bundle.single_exon_reads:
            ex = read["exons"][0]
            key = (
                read["strand"],
                ex.start // args.single_exon_bin_size,
                ex.end // args.single_exon_bin_size,
            )
            groups[key].append(read)
        for group in groups.values():
            total_weight = sum(r["weight"] for r in group)
            if total_weight < args.min_single_exon_flow and not args.emit_all:
                fstats["single_exon_min_flow"] += 1
                continue
            avg_start = int(sum(r["exons"][0].start * r["weight"] for r in group) / total_weight)
            avg_end = int(sum(r["exons"][0].end * r["weight"] for r in group) / total_weight)
            candidates.append(
                {
                    "exons": [Exon(avg_start, avg_end)],
                    "strand": group[0]["strand"],
                    "flow": total_weight,
                    "source": "flow",
                }
            )

    if not candidates:
        return [], fstats

    if args.isofrac > 0 and not args.emit_all:
        max_flow = max(t["flow"] for t in candidates)
        cutoff = max_flow * args.isofrac
        filtered: List[Dict[str, object]] = []
        for t in candidates:
            abs_min = args.min_single_exon_flow if len(t["exons"]) == 1 else args.min_multi_exon_flow
            if t["flow"] >= abs_min and t["flow"] >= cutoff:
                filtered.append(t)
            else:
                fstats["iso_frac"] += 1
        candidates = filtered

    final_candidates: List[Dict[str, object]] = []
    for t in candidates:
        exon_bp = sum(exon_len(ex) for ex in t["exons"])
        if exon_bp == 0:
            fstats["structure"] += 1
            if args.emit_all:
                continue
            else:
                continue
        avg_cov = t["flow"] * 1000.0 / exon_bp if exon_bp > 0 else 0.0
        min_cov = args.min_avg_cov_single if len(t["exons"]) == 1 else args.min_avg_cov_multi
        if avg_cov < min_cov and not args.emit_all:
            fstats["avg_cov"] += 1
            continue

        refine_terminals_for_transcript(t, bundle.left_votes, bundle.right_votes, args)
        if len(t["exons"]) > 1:
            corrected = correct_junctions_with_consensus(
                t["exons"],
                donor_counts,
                acceptor_counts,
                chrom,
                t.get("strand", "."),
                fasta,
                window=args.junction_consensus_window,
                motif_bonus=args.consensus_motif_bonus,
            )
            t["exons"] = merge_and_clean_exons(corrected, args.min_exon_len)
        else:
            t["exons"] = merge_and_clean_exons(t["exons"], args.min_exon_len)

        if not t["exons"]:
            continue
        if not validate_transcript_structure(t["exons"], args) and not args.emit_all:
            fstats["structure"] += 1
            continue

        if args.max_transcript_cov_cv < 99.0:
            cv = get_transcript_coverage_cv(t["exons"], cov_array, cov_offset)
            if cv >= args.max_transcript_cov_cv and not args.emit_all:
                fstats["cov_cv"] += 1
                continue
        final_candidates.append(t)

    return final_candidates, fstats


def assemble_bundle(
    bam: pysam.AlignmentFile,
    chrom: str,
    bstart: int,
    bend: int,
    args,
    total_primary: int,
    fasta: Optional[pysam.FastaFile] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, int], Counter, Counter, Counter, Counter]:
    stats: Dict[str, int] = {
        "total_reads": 0,
        "unmapped": 0,
        "qcfail": 0,
        "supplementary": 0,
        "low_mapq": 0,
        "noisy": 0,
        "no_exons": 0,
        "no_exons_after_merge": 0,
        "single_exon_too_short": 0,
        "passed_filters": 0,
    }

    raw_transfrags: List[Transfrag] = []
    donor_counts: Counter = Counter()
    acceptor_counts: Counter = Counter()
    bundle = SpliceBundle(chrom, bstart, bend)

    cov_array: Optional[np.ndarray]
    cov_offset: int
    if args.max_transcript_cov_cv < 99.0:
        cov_array, cov_offset = build_coverage_array(bam, chrom, bstart, bend, args.assembly_min_mapq)
    else:
        cov_array, cov_offset = (None, 0)

    for aln in safe_fetch(bam, chrom, bstart, bend):
        stats["total_reads"] += 1
        if aln.is_unmapped:
            stats["unmapped"] += 1
            continue
        if aln.is_qcfail:
            stats["qcfail"] += 1
            continue
        if aln.is_supplementary and not args.assembly_include_supplementary:
            stats["supplementary"] += 1
            continue
        if aln.mapping_quality < args.assembly_min_mapq:
            stats["low_mapq"] += 1
            continue
        if too_noisy(aln, args.max_softclip_fraction, args.max_nm_per_kb, args.min_aligned_ref_bases):
            stats["noisy"] += 1
            continue

        exons_simple, _ = parse_cigar_simple(aln)
        if not exons_simple:
            stats["no_exons"] += 1
            continue
        exons = merge_and_clean_exons(exons_simple, 1)
        if not exons:
            stats["no_exons_after_merge"] += 1
            continue
        if len(exons) == 1 and exon_len(exons[0]) < args.min_single_exon_len:
            stats["single_exon_too_short"] += 1
            continue

        stats["passed_filters"] += 1
        strand = strand_from_tags(aln)
        weight = get_read_weight(aln)
        raw_transfrags.append(Transfrag(list(exons), strand, weight))

        exons_anchored, juncs_anchored = parse_cigar_with_anchors(aln, args.min_anchor_len)
        for d, a in juncs_anchored:
            donor_counts[d] += weight
            acceptor_counts[a] += weight
        bundle.add_read(exons_anchored or exons, juncs_anchored, strand, weight, args.min_single_exon_len)

    stats["raw_transfrags"] = len(raw_transfrags)

    transfrag_candidates, transfrag_stats = assemble_from_transfrags(
        raw_transfrags, donor_counts, acceptor_counts, chrom, args, fasta
    )

    flow_candidates, flow_stats = assemble_from_flow(
        bundle, args, donor_counts, acceptor_counts, chrom, fasta, cov_array, cov_offset
    )

    post_transfrag: List[Dict[str, object]] = []
    for t in transfrag_candidates:
        refine_terminals_for_transcript(t, bundle.left_votes, bundle.right_votes, args)
        if len(t["exons"]) > 1:
            corrected = correct_junctions_with_consensus(
                t["exons"],
                donor_counts,
                acceptor_counts,
                chrom,
                t.get("strand", "."),
                fasta,
                window=args.junction_consensus_window,
                motif_bonus=args.consensus_motif_bonus,
            )
            t["exons"] = merge_and_clean_exons(corrected, args.min_exon_len)
        else:
            t["exons"] = merge_and_clean_exons(t["exons"], args.min_exon_len)
        if not t["exons"]:
            continue
        if args.max_transcript_cov_cv < 99.0:
            cv = get_transcript_coverage_cv(t["exons"], cov_array, cov_offset)
            if cv >= args.max_transcript_cov_cv and not args.emit_all:
                transfrag_stats["cov_cv"] += 1
                continue
        post_transfrag.append(t)

    candidates = post_transfrag + flow_candidates
    stats["transfrag_candidates"] = len(post_transfrag)
    stats["flow_candidates"] = len(flow_candidates)

    if not candidates:
        return [], stats, transfrag_stats, flow_stats, donor_counts, acceptor_counts

    if args.collapse_boundary_tol > 0:
        candidates = collapse_duplicates(candidates, args.collapse_boundary_tol)

    for t in candidates:
        exon_bp = sum(exon_len(ex) for ex in t["exons"])
        rpk, fpkm = tpm_fpkm(t["flow"], exon_bp, total_primary)
        t["_tpm_raw"] = rpk
        t["_fpkm"] = fpkm

    tpm_sum = sum(t.get("_tpm_raw", 0.0) for t in candidates) or 1.0
    for t in candidates:
        t["tpm"] = 1e6 * t.get("_tpm_raw", 0.0) / tpm_sum

    if args.min_tpm > 0 and not args.emit_all:
        kept = [t for t in candidates if t["tpm"] >= args.min_tpm]
        transfrag_stats["tpm"] += len(candidates) - len(kept)
        candidates = kept

    stats["final_candidates"] = len(candidates)

    records: List[Dict[str, object]] = []
    gene_id = f"{chrom}:{bstart + 1}-{bend}"
    for idx, t in enumerate(sorted(candidates, key=lambda x: -x["flow"])):
        if not t["exons"]:
            continue
        tx_id = f"{gene_id}|Tx{idx + 1}"
        tx_start = t["exons"][0].start + 1
        tx_end = t["exons"][-1].end
        attrs_tx = {
            "gene_id": gene_id,
            "transcript_id": tx_id,
            "cov": f"{t['flow']:.2f}",
            "TPM": f"{t.get('tpm', 0.0):.3f}",
            "FPKM": f"{t.get('_fpkm', 0.0):.3f}",
            "source": t.get("source", "mixed"),
        }
        records.append(
            {
                "chrom": chrom,
                "feature": "transcript",
                "start": tx_start,
                "end": tx_end,
                "strand": t.get("strand", "."),
                "attrs": attrs_tx,
                "exons": t["exons"],
            }
        )
        for exon_idx, ex in enumerate(t["exons"], 1):
            attrs_ex = {
                "gene_id": gene_id,
                "transcript_id": tx_id,
                "exon_number": exon_idx,
            }
            records.append(
                {
                    "chrom": chrom,
                    "feature": "exon",
                    "start": ex.start + 1,
                    "end": ex.end,
                    "strand": t.get("strand", "."),
                    "attrs": attrs_ex,
                }
            )

    return records, stats, transfrag_stats, flow_stats, donor_counts, acceptor_counts


def worker_emit_shard(task):
    (
        chrom,
        bstart,
        bend,
        tmp_dir,
        mode,
        bam_path,
        args_dict,
        fasta_path,
    ) = task
    bam = None
    fasta = None
    try:
        bam = pysam.AlignmentFile(bam_path, mode, threads=1)
        if fasta_path:
            fasta = pysam.FastaFile(fasta_path)
        args = SimpleNamespace(**args_dict)
        records, stats, tf_stats, flow_stats, donor_counts, acceptor_counts = assemble_bundle(
            bam,
            chrom,
            bstart,
            bend,
            args,
            args.total_primary,
            fasta=fasta,
        )
        if records:
            fd, path = tempfile.mkstemp(
                prefix=f"longtie_{chrom}_{bstart}_",
                suffix=".gtf",
                dir=tmp_dir,
            )
            with os.fdopen(fd, "w") as gout:
                gout.write(
                    "\n".join(
                        records_to_gtf_lines(
                            [r for r in records if r["feature"] == "transcript"]
                            + [r for r in records if r["feature"] == "exon"]
                        )
                    )
                    + "\n"
                )
            return path, stats, tf_stats, flow_stats, donor_counts, acceptor_counts, records
        return None, stats, tf_stats, flow_stats, donor_counts, acceptor_counts, records
    except Exception:
        _log(f"[worker-error] In {chrom}:{bstart}-{bend}\n{traceback.format_exc()}")
    finally:
        if bam:
            bam.close()
        if fasta:
            fasta.close()
    return None, {}, Counter(), Counter(), Counter(), Counter(), []


def main() -> None:
    parser = argparse.ArgumentParser(
        description="longtie_hybrid - Long-read transcript assembler with StringTie parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g_main = parser.add_argument_group("Main I/O")
    g_main.add_argument("input_bam", help="Input BAM/CRAM file (indexed)")
    g_main.add_argument("output_gtf", help="Output assembled GTF path")
    g_main.add_argument("genome_fa", help="Reference genome FASTA (for motif lookups)")

    g_exec = parser.add_argument_group("Execution")
    g_exec.add_argument("--threads", "-t", type=int, default=4, help="Threads for initial scan/bundling")
    g_exec.add_argument("--workers", "-p", type=int, default=4, help="Number of worker threads")
    g_exec.add_argument("--chrom", help="Restrict processing to a single chromosome")
    g_exec.add_argument("--stringtie-log", help="Reuse bundle coordinates from a StringTie log")
    g_exec.add_argument("--stringtie-gtf", help="Reference/guide GTF for diagnostics")

    g_bundle = parser.add_argument_group("Bundling")
    g_bundle.add_argument("--max_bundle_gap", type=int, default=100, help="Max gap between reads within a bundle")
    g_bundle.add_argument("--bundle_min_mapq", type=int, default=0, help="Minimum MAPQ for bundling stage")
    g_bundle.add_argument(
        "--bundle_include_supplementary",
        action="store_true",
        default=True,
        help="Include supplementary alignments during bundling",
    )
    g_bundle.add_argument(
        "--bundle_include_secondary",
        action="store_true",
        default=True,
        help="Include secondary alignments during bundling",
    )

    g_asm = parser.add_argument_group("Assembly parameters")
    g_asm.add_argument("--assembly_min_mapq", type=int, default=0, help="Minimum MAPQ for assembly stage")
    g_asm.add_argument(
        "--assembly_include_supplementary",
        action="store_true",
        default=False,
        help="Include supplementary reads during assembly",
    )
    g_asm.add_argument("--min_transfrag_weight", type=float, default=0.5, help="Minimum weight for transfrag candidates")
    g_asm.add_argument("--min_avg_cov_multi", type=float, default=0.5, help="Min avg coverage for multi-exon transfrags")
    g_asm.add_argument("--min_avg_cov_single", type=float, default=1.5, help="Min avg coverage for single-exon transfrags")
    g_asm.add_argument("--isofrac", type=float, default=0.01, help="Isoform fraction filter per locus")
    g_asm.add_argument("--min_single_exon_len", type=int, default=180, help="Minimum single-exon transcript length")
    g_asm.add_argument("--emit-all", action="store_true", default=False, help="Disable pruning thresholds")

    g_flow = parser.add_argument_group("Flow assembly")
    g_flow.add_argument("--min_multi_exon_flow", type=float, default=1.0, help="Min flow for multi-exon paths")
    g_flow.add_argument("--min_single_exon_flow", type=float, default=5.0, help="Min flow for single-exon clusters")
    g_flow.add_argument("--min_anchor_len", type=int, default=15, help="Minimum splice anchor length")
    g_flow.add_argument("--max_flow_paths", type=int, default=100, help="Maximum extracted flow paths per bundle")
    g_flow.add_argument("--allow_single_exon", action="store_true", help="Enable single-exon flow assembly")
    g_flow.add_argument("--single_exon_bin_size", type=int, default=100, help="Bin size for single-exon clustering")

    g_term = parser.add_argument_group("Terminal refinement")
    g_term.add_argument("--terminal_search_radius", type=int, default=3000, help="Terminal search radius for KDE refinement")
    g_term.add_argument("--terminal_kde_bandwidth", type=float, default=75.0, help="KDE bandwidth for terminal estimation")

    g_filter = parser.add_argument_group("Filtering")
    g_filter.add_argument("--min_tpm", type=float, default=0.0, help="Minimum TPM threshold")
    g_filter.add_argument("--collapse_boundary_tol", type=int, default=50, help="Boundary tolerance for collapsing transcripts")
    g_filter.add_argument("--max_softclip_fraction", type=float, default=0.35, help="Max softclip fraction per read")
    g_filter.add_argument("--max_nm_per_kb", type=float, default=60.0, help="Max mismatches per kilobase")
    g_filter.add_argument("--min_aligned_ref_bases", type=int, default=350, help="Minimum aligned reference bases")
    g_filter.add_argument("--min_intron_len", type=int, default=20, help="Minimum intron length")
    g_filter.add_argument("--min_internal_exon_len", type=int, default=3, help="Minimum internal exon length")
    g_filter.add_argument("--min_terminal_exon_len", type=int, default=5, help="Minimum terminal exon length")
    g_filter.add_argument("--min_exon_len", type=int, default=10, help="Minimum exon length after refinement")
    g_filter.add_argument("--max_transcript_cov_cv", type=float, default=1.5, help="Maximum coverage CV within transcript")

    g_junc = parser.add_argument_group("Junction consensus")
    g_junc.add_argument("--junction_consensus_window", type=int, default=10, help="Consensus search window")
    g_junc.add_argument("--consensus_motif_bonus", type=float, default=0.15, help="Bonus added for canonical motifs")

    g_dbg = parser.add_argument_group("Diagnostics")
    g_dbg.add_argument("--debug-tsv", help="Write per-bundle diagnostics TSV")
    g_dbg.add_argument("--debug-junctions-tsv", help="Write donor/acceptor tallies TSV")

    args = parser.parse_args()

    mode = "rc" if args.input_bam.endswith(".cram") else "rb"

    if args.emit_all:
        args.isofrac = 0.0
        args.min_tpm = 0.0
        args.min_transfrag_weight = 0.0
        args.min_avg_cov_multi = 0.0
        args.min_avg_cov_single = 0.0
        args.min_multi_exon_flow = 0.0
        args.min_single_exon_flow = 0.0

    _log("=" * 80)
    _log("Hybrid long-read transcript assembly")
    _log("=" * 80)

    _log("Initializing and counting reads...")
    with pysam.AlignmentFile(args.input_bam, mode, threads=args.threads) as bam0:
        ref_lens = {r: l for r, l in zip(bam0.references, bam0.lengths)}
        total_primary = bam0.mapped
    _log(f"Found ~{total_primary} mapped reads for normalization.")
    args.total_primary = max(total_primary, 1)

    if args.stringtie_log:
        _log(f"Parsing StringTie bundles from {args.stringtie_log} ...")
        st_bundles = parse_stringtie_bundles(args.stringtie_log)
        if args.chrom:
            st_bundles = [b for b in st_bundles if b[0] == args.chrom]
        if not st_bundles:
            _log("WARNING: No bundles parsed from StringTie log. Falling back to auto-bundling.")
            targets = [(args.chrom, 0, ref_lens.get(args.chrom, 0))] if args.chrom else [(c, 0, l) for c, l in ref_lens.items()]
            stringtie_bundles = False
        else:
            targets = st_bundles
            stringtie_bundles = True
            _log(f"Using {len(targets)} bundles from StringTie log.")
    else:
        targets = [(args.chrom, 0, ref_lens.get(args.chrom, 0))] if args.chrom else [(c, 0, l) for c, l in ref_lens.items()]
        stringtie_bundles = False

    all_bundles: List[Tuple[str, int, int]] = []
    if stringtie_bundles:
        for chrom, start, end in targets:
            if chrom not in ref_lens:
                continue
            all_bundles.append((chrom, max(0, start), min(ref_lens[chrom], end)))
    else:
        _log("Bundling read coverage (auto)...")
        with pysam.AlignmentFile(args.input_bam, mode, threads=args.threads) as bam_bundling:
            for chrom, start, end in targets:
                if chrom not in ref_lens:
                    continue
                _log(f"Bundling on {chrom} ...")
                bundles = bundle_intervals(
                    bam_bundling,
                    chrom,
                    start,
                    end,
                    args.max_bundle_gap,
                    args.bundle_min_mapq,
                    include_supp=args.bundle_include_supplementary,
                    include_secondary=args.bundle_include_secondary,
                )
                all_bundles.extend((chrom, b0, b1) for (b0, b1) in bundles)
                _log(f"Found {len(bundles)} bundles on {chrom}.")
        _log(f"Total bundles: {len(all_bundles)}")

    guide_index = parse_gtf(args.stringtie_gtf) if args.stringtie_gtf else None

    tmp_dir = tempfile.mkdtemp(prefix="longtie_")
    _log(f"Assembling transcripts using {args.workers} workers...")

    args_dict = vars(args).copy()

    tasks = [
        (
            chrom,
            bstart,
            bend,
            tmp_dir,
            mode,
            args.input_bam,
            args_dict,
            args.genome_fa,
        )
        for (chrom, bstart, bend) in all_bundles
    ]

    shard_paths: List[str] = []
    bundle_stats: List[Tuple[Dict[str, int], Counter, Counter, List[Dict[str, object]], Counter, Counter, Tuple[str, int, int]]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i, result in enumerate(executor.map(worker_emit_shard, tasks)):
            (
                shard_path,
                stats,
                tf_stats,
                flow_stats,
                donor_counts,
                acceptor_counts,
                records,
            ) = result
            chrom, bstart, bend = tasks[i][0], tasks[i][1], tasks[i][2]
            if shard_path:
                shard_paths.append(shard_path)
            bundle_stats.append((stats, tf_stats, flow_stats, records, donor_counts, acceptor_counts, (chrom, bstart, bend)))
            if (i + 1) % 50 == 0:
                _log(f"Processed {i + 1}/{len(tasks)} bundles...")

    _log(f"Concatenating {len(shard_paths)} result shards...")
    with open(args.output_gtf, "wb") as final_out:
        for path in shard_paths:
            with open(path, "rb") as shard_in:
                final_out.write(shard_in.read())
            os.remove(path)

    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    _log(f"SUCCESS: Wrote final GTF to {args.output_gtf}")

    if args.debug_tsv:
        header = [
            "chrom",
            "bstart",
            "bend",
            "total_reads",
            "unmapped",
            "qcfail",
            "supplementary",
            "low_mapq",
            "noisy",
            "no_exons",
            "no_exons_after_merge",
            "single_exon_too_short",
            "passed_filters",
            "raw_transfrags",
            "transfrag_candidates",
            "flow_candidates",
            "final_candidates",
            "tf_iso_frac",
            "tf_min_weight",
            "tf_avg_cov",
            "tf_structure",
            "tf_cov_cv",
            "tf_tpm",
            "flow_iso_frac",
            "flow_avg_cov",
            "flow_structure",
            "flow_cov_cv",
            "flow_single_exon_min_flow",
            "flow_paths",
        ]
        if guide_index is not None:
            header += ["ex_tp", "ex_p", "ex_r", "in_tp", "in_p", "in_r"]
        with open(args.debug_tsv, "w") as dbg_out:
            dbg_out.write("\t".join(header) + "\n")
            for stats, tf_stats, flow_stats, records, _, _, (chrom, bstart, bend) in bundle_stats:
                row = [
                    chrom,
                    str(bstart),
                    str(bend),
                    str(stats.get("total_reads", 0)),
                    str(stats.get("unmapped", 0)),
                    str(stats.get("qcfail", 0)),
                    str(stats.get("supplementary", 0)),
                    str(stats.get("low_mapq", 0)),
                    str(stats.get("noisy", 0)),
                    str(stats.get("no_exons", 0)),
                    str(stats.get("no_exons_after_merge", 0)),
                    str(stats.get("single_exon_too_short", 0)),
                    str(stats.get("passed_filters", 0)),
                    str(stats.get("raw_transfrags", 0)),
                    str(stats.get("transfrag_candidates", 0)),
                    str(stats.get("flow_candidates", 0)),
                    str(stats.get("final_candidates", 0)),
                    str(tf_stats.get("iso_frac", 0)),
                    str(tf_stats.get("min_weight", 0)),
                    str(tf_stats.get("avg_cov", 0)),
                    str(tf_stats.get("structure", 0)),
                    str(tf_stats.get("cov_cv", 0)),
                    str(tf_stats.get("tpm", 0)),
                    str(flow_stats.get("iso_frac", 0)),
                    str(flow_stats.get("avg_cov", 0)),
                    str(flow_stats.get("structure", 0)),
                    str(flow_stats.get("cov_cv", 0)),
                    str(flow_stats.get("single_exon_min_flow", 0)),
                    str(flow_stats.get("flow_paths", 0)),
                ]
                if guide_index is not None:
                    refs = per_bundle_ref_subset(guide_index, chrom, bstart + 1, bend)
                    ours = [r for r in records if isinstance(r, dict) and r.get("feature") == "transcript"]
                    metrics = cmp_exon_intron_sets(ours, refs) if (ours or refs) else {
                        "ex_tp": 0,
                        "ex_p": 0,
                        "ex_r": 0,
                        "in_tp": 0,
                        "in_p": 0,
                        "in_r": 0,
                    }
                    row.extend(str(metrics[k]) for k in ["ex_tp", "ex_p", "ex_r", "in_tp", "in_p", "in_r"])
                dbg_out.write("\t".join(row) + "\n")
        _log(f"Diagnostics written to {args.debug_tsv}")

    if args.debug_junctions_tsv:
        with open(args.debug_junctions_tsv, "w") as junc_out:
            junc_out.write("chrom\tbstart\tbend\ttype\tposition\tweight\n")
            for _, _, _, _, donor_counts, acceptor_counts, (chrom, bstart, bend) in bundle_stats:
                for pos, weight in donor_counts.items():
                    junc_out.write(f"{chrom}\t{bstart}\t{bend}\tdonor\t{pos}\t{weight:.3f}\n")
                for pos, weight in acceptor_counts.items():
                    junc_out.write(f"{chrom}\t{bstart}\t{bend}\tacceptor\t{pos}\t{weight:.3f}\n")
        _log(f"Junction diagnostics written to {args.debug_junctions_tsv}")


if __name__ == "__main__":
    main()
