#include "parity_decisions.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <pthread.h>

namespace {

bool        g_enabled = false;
bool        g_initialized = false;
FILE*       g_fp = nullptr;
std::string g_chrom_filter;
bool        g_chrom_set = false;
unsigned long g_range_lo = 0;
unsigned long g_range_hi = 0;
bool        g_range_set = false;
std::unordered_set<std::string> g_steps;
bool        g_steps_set = false;
pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

void parse_range(const char* s) {
    const char* dash = std::strchr(s, '-');
    if (!dash) return;
    g_range_lo = std::strtoul(s, nullptr, 10);
    g_range_hi = std::strtoul(dash + 1, nullptr, 10);
    g_range_set = true;
}

void parse_steps(const char* s) {
    const char* p = s;
    while (*p) {
        const char* q = p;
        while (*q && *q != ',') q++;
        if (q > p) g_steps.emplace(p, q - p);
        if (!*q) break;
        p = q + 1;
    }
    g_steps_set = !g_steps.empty();
}

} // namespace

extern "C" void pd_init_from_env(void) {
    pthread_mutex_lock(&g_mu);
    if (g_initialized) { pthread_mutex_unlock(&g_mu); return; }
    g_initialized = true;

    const char* path = std::getenv("STRINGTIE_PARITY_LOG");
    if (!path || !*path) { pthread_mutex_unlock(&g_mu); return; }

    g_fp = std::fopen(path, "w");
    if (!g_fp) {
        std::fprintf(stderr, "[parity_decisions] failed to open %s\n", path);
        pthread_mutex_unlock(&g_mu);
        return;
    }
    std::setvbuf(g_fp, nullptr, _IOLBF, 0);

    const char* c = std::getenv("STRINGTIE_PARITY_FILTER_CHROM");
    if (c && *c) { g_chrom_filter = c; g_chrom_set = true; }

    const char* r = std::getenv("STRINGTIE_PARITY_FILTER_RANGE");
    if (r && *r) parse_range(r);

    const char* st = std::getenv("STRINGTIE_PARITY_FILTER_STEPS");
    if (st && *st) parse_steps(st);

    g_enabled = true;
    std::fprintf(stderr,
                 "[parity_decisions] enabled: log=%s chrom=%s range=%lu-%lu steps=%zu\n",
                 path,
                 g_chrom_set ? g_chrom_filter.c_str() : "(any)",
                 g_range_lo, g_range_hi, g_steps.size());

    std::fprintf(g_fp, "{\"step\":\"_meta\",\"tool\":\"stringtie\",\"payload\":{\"version\":1}}\n");
    pthread_mutex_unlock(&g_mu);
}

extern "C" int pd_enabled(void) {
    return g_enabled ? 1 : 0;
}

extern "C" void pd_emit(const char* step,
                        const char* chrom,
                        unsigned long start,
                        unsigned long end,
                        char strand,
                        const char* payload_json) {
    if (!g_enabled) return;
    if (g_steps_set && (!step || g_steps.find(step) == g_steps.end())) return;
    if (g_chrom_set && chrom && g_chrom_filter != chrom) return;
    if (g_range_set && !(start == 0 && end == 0)) {
        if (end < g_range_lo || start > g_range_hi) return;
    }

    pthread_mutex_lock(&g_mu);
    if (g_fp) {
        if (chrom && *chrom) {
            std::fprintf(g_fp,
                         "{\"step\":\"%s\",\"tool\":\"stringtie\",\"chrom\":\"%s\",\"start\":%lu,\"end\":%lu,\"strand\":\"%c\",\"payload\":{%s}}\n",
                         step, chrom, start, end, strand, payload_json ? payload_json : "");
        } else {
            std::fprintf(g_fp,
                         "{\"step\":\"%s\",\"tool\":\"stringtie\",\"start\":%lu,\"end\":%lu,\"strand\":\"%c\",\"payload\":{%s}}\n",
                         step, start, end, strand, payload_json ? payload_json : "");
        }
    }
    pthread_mutex_unlock(&g_mu);
}

extern "C" void pd_flush(void) {
    pthread_mutex_lock(&g_mu);
    if (g_fp) std::fflush(g_fp);
    pthread_mutex_unlock(&g_mu);
}
