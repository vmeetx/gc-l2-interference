/* gpuwatch.c -- NVML per-process GPU watcher for the PAIRS1 runner (prereg card sections 14i, 14i-b, 16a).
 *
 *   gpuwatch --out FILE [--interval-ms 100] [--gpus 0,1,...]     watch until SIGTERM / SIGINT
 *   gpuwatch --probe [--gpus ...]                                 check NVML and per-process sampling, exit
 *   gpuwatch --now-mono                                           print CLOCK_MONOTONIC ns (the runner's clock), exit
 *
 * Every line carries a CLOCK_MONOTONIC timestamp (mono_ns): label windows, durations and gaps are computed in
 * monotonic time; wall_ns is for humans only (the wall clock can step, e.g. NTP; amendment 4b 16a).
 * Every interval, for every listed GPU (NVML index), nvmlDeviceGetProcessUtilization(dev, buf, &n, last_ts)
 * and one line per driver sample:
 *     wall_ns gpu uuid pid uid smUtil memUtil sample_ts_us starttime sample_mono_ns
 * sample_ts_us is the driver's wall-clock stamp; sample_mono_ns converts it with this poll's wall-to-monotonic
 * offset. last_ts[gpu] advances to the newest sample timestamp, so every driver sample is written once.
 * Every 1 s per GPU: "RESCHK wall_ns gpu count mono_ns" then one "RESIDENT wall_ns gpu pid uid used_mem_bytes
 * starttime mono_ns" per process from nvmlDeviceGetComputeRunningProcesses. Every interval: "HB wall_ns mono_ns".
 * uid comes from /proc/<pid>/status (Uid line), cached by pid + process start time (/proc/<pid>/stat field 22),
 * -1 when unreadable or when the pid changed hands during the read (the runner treats -1 as foreign).
 * NVML_ERROR_NOT_FOUND = no samples (no activity); NVML_ERROR_INSUFFICIENT_SIZE -> grow the buffer and retry;
 * any other error -> "ERR wall_ns gpu call mono_ns message" (at most once per second per GPU and call) and the
 * watcher keeps running. At start: driver and NVML versions and one "GPU" line per device; once a GPU has >= 10
 * distinct sample timestamps and >= 10 s have passed: "SAMPLE_PERIOD_US gpu median_spacing" (the labelling
 * resolution). Output is line-buffered. SIGTERM / SIGINT -> "STOP wall_ns mono_ns", flush, exit 0.
 * Build: gcc -O2 gpuwatch.c -I<cuda>/include -lnvidia-ml -o gpuwatch
 *
 * Privacy: the file holds pids and numeric uids of every process on the watched GPUs (no names, no
 * command lines). It stays in the batch directory on the cluster and is never committed.
 */
#define _GNU_SOURCE
#include <nvml.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAXG 64
#define PERIOD_CAP 4096

static volatile sig_atomic_t g_stop = 0;
static void on_term(int s) { (void)s; g_stop = 1; }

static unsigned long long now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (unsigned long long)t.tv_sec * 1000000000ull + (unsigned long long)t.tv_nsec;
}
/* CLOCK_MONOTONIC: the clock every window, duration and gap is computed in (amendment 4b 16a). */
static unsigned long long mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (unsigned long long)t.tv_sec * 1000000000ull + (unsigned long long)t.tv_nsec;
}

static long uid_of(unsigned pid) {
    char p[64], line[256];
    long uid = -1;
    snprintf(p, sizeof p, "/proc/%u/status", pid);
    FILE* f = fopen(p, "r");
    if (!f) return -1;
    while (fgets(line, sizeof line, f))
        if (strncmp(line, "Uid:", 4) == 0) { uid = strtol(line + 4, NULL, 10); break; }
    fclose(f);
    return uid;
}

/* Process start time (field 22 of /proc/<pid>/stat, clock ticks since boot); 0 if unreadable. */
static unsigned long long starttime_of(unsigned pid) {
    char p[64], buf[1024];
    snprintf(p, sizeof p, "/proc/%u/stat", pid);
    FILE* f = fopen(p, "r");
    if (!f) return 0;
    size_t k = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[k] = 0;
    char* q = strrchr(buf, ')');   /* comm may contain spaces and parentheses */
    if (!q) return 0;
    q += 2;                        /* field 3 (state) */
    for (int fld = 3; fld < 22 && *q; ++fld) { q = strchr(q, ' '); if (!q) return 0; ++q; }
    return strtoull(q, NULL, 10);
}
/* Owner uid keyed by pid + start time (amendment 4, 14i-b): a reused pid never inherits a cached owner. */
struct Owner { unsigned pid; unsigned long long st; long uid; };
static struct Owner g_own[1024];
static long owner_uid(unsigned pid, unsigned long long* st_out) {
    const unsigned long long st = starttime_of(pid);
    *st_out = st;
    struct Owner* o = &g_own[pid % 1024];
    if (st && o->pid == pid && o->st == st) return o->uid;
    long uid = uid_of(pid);
    if (starttime_of(pid) != st) uid = -1;   /* the pid changed hands while we read it: unknown = foreign */
    if (st) { o->pid = pid; o->st = st; o->uid = uid; }
    return uid;
}

static int cmp_ull(const void* a, const void* b) {
    unsigned long long x = *(const unsigned long long*)a, y = *(const unsigned long long*)b;
    return x < y ? -1 : x > y;
}

struct Gpu {
    int idx, ok;
    nvmlDevice_t h;
    char uuid[96];
    unsigned long long last_ts;
    nvmlProcessUtilizationSample_t* buf; unsigned cap;
    nvmlProcessInfo_t* pinfo; unsigned pcap;
    unsigned long long ts[PERIOD_CAP]; int nts, period_logged;
    unsigned long long last_err_util, last_err_res;   /* monotonic ns of the last ERR line per call */
};

static void err_line(FILE* o, unsigned long long wall, unsigned long long mono, struct Gpu* g, const char* call,
                     const char* msg, unsigned long long* last) {
    if (*last && mono - *last < 1000000000ull) return;   /* at most once per second per GPU and call */
    *last = mono;
    fprintf(o, "ERR %llu %d %s %llu %s\n", wall, g->idx, call, mono, msg);
}

static void poll_util(FILE* o, unsigned long long wall, unsigned long long mono, struct Gpu* g) {
    unsigned n = g->cap;
    nvmlReturn_t r = nvmlDeviceGetProcessUtilization(g->h, g->buf, &n, g->last_ts);
    if (r == NVML_ERROR_INSUFFICIENT_SIZE) {
        unsigned nc = n > g->cap ? n + 16 : g->cap * 2;
        nvmlProcessUtilizationSample_t* nb = realloc(g->buf, nc * sizeof *nb);
        if (!nb) { err_line(o, wall, mono, g, "procutil", "out_of_memory", &g->last_err_util); return; }
        g->buf = nb; g->cap = nc; n = nc;
        r = nvmlDeviceGetProcessUtilization(g->h, g->buf, &n, g->last_ts);
    }
    if (r == NVML_ERROR_NOT_FOUND) return;          /* no samples since last_ts: no activity */
    if (r != NVML_SUCCESS) { err_line(o, wall, mono, g, "procutil", nvmlErrorString(r), &g->last_err_util); return; }
    unsigned long long mx = g->last_ts;
    const long long off = (long long)wall - (long long)mono;   /* this poll's wall-to-monotonic offset */
    for (unsigned i = 0; i < n; ++i) {
        const nvmlProcessUtilizationSample_t* s = &g->buf[i];
        if (s->timeStamp <= g->last_ts) continue;   /* already written */
        unsigned long long st = 0;
        const long uid = owner_uid(s->pid, &st);
        const long long smono = (long long)(s->timeStamp * 1000ull) - off;
        fprintf(o, "%llu %d %s %u %ld %u %u %llu %llu %lld\n", wall, g->idx, g->uuid, s->pid, uid, s->smUtil, s->memUtil,
                s->timeStamp, st, smono);
        if (s->timeStamp > mx) mx = s->timeStamp;
        if (!g->period_logged && g->nts < PERIOD_CAP) g->ts[g->nts++] = s->timeStamp;
    }
    g->last_ts = mx;
}

static void poll_resident(FILE* o, unsigned long long wall, unsigned long long mono, struct Gpu* g) {
    unsigned c = g->pcap;
    nvmlReturn_t r = nvmlDeviceGetComputeRunningProcesses(g->h, &c, g->pinfo);
    if (r == NVML_ERROR_INSUFFICIENT_SIZE) {
        unsigned nc = c > g->pcap ? c + 16 : g->pcap * 2;
        nvmlProcessInfo_t* nb = realloc(g->pinfo, nc * sizeof *nb);
        if (!nb) { err_line(o, wall, mono, g, "resident", "out_of_memory", &g->last_err_res); return; }
        g->pinfo = nb; g->pcap = nc; c = nc;
        r = nvmlDeviceGetComputeRunningProcesses(g->h, &c, g->pinfo);
    }
    if (r != NVML_SUCCESS) { err_line(o, wall, mono, g, "resident", nvmlErrorString(r), &g->last_err_res); return; }
    fprintf(o, "RESCHK %llu %d %u %llu\n", wall, g->idx, c, mono);
    for (unsigned i = 0; i < c; ++i) {
        unsigned long long st = 0;
        const long uid = owner_uid(g->pinfo[i].pid, &st);
        fprintf(o, "RESIDENT %llu %d %u %ld %llu %llu %llu\n", wall, g->idx, g->pinfo[i].pid, uid,
                g->pinfo[i].usedGpuMemory, st, mono);
    }
}

static void log_period(FILE* o, struct Gpu* g) {
    int n = 0;
    qsort(g->ts, g->nts, sizeof g->ts[0], cmp_ull);
    for (int i = 0; i < g->nts; ++i) if (i == 0 || g->ts[i] != g->ts[n - 1]) g->ts[n++] = g->ts[i];
    unsigned long long d[PERIOD_CAP];
    int m = 0;
    for (int i = 1; i < n; ++i) d[m++] = g->ts[i] - g->ts[i - 1];
    qsort(d, m, sizeof d[0], cmp_ull);
    fprintf(o, "SAMPLE_PERIOD_US %d %llu (from %d distinct sample timestamps)\n", g->idx, m ? d[m / 2] : 0ull, n);
    g->period_logged = 1;
}

/* T1 fast clock sampler (--clk-us N). API choice: nvmlDeviceGetClockInfo(SM) + clock-event reasons polled every
 * N us (survivor: direct, cheap); nvmlDeviceGetSamples(NVML_PROCESSOR_CLK_SAMPLES) read once per second only to
 * measure the DRIVER's real update interval (its own sample timestamps); nvidia-smi rejected (100 ms, the contested
 * observer); DCGM rejected (not on the nodes); CUPTI rejected (perturbs the co-run). Output, one GPU per process:
 *   CLK mono_ns sm_mhz reasons_hex          on every value change (and the first sample)
 *   CLKHB mono_ns polls                     every 100 ms
 *   CLKDRV mono_ns n median_update_us       driver sample timestamps, once per second
 *   CLK_STATS polls=.. changes=.. change_rate_hz=.. median_call_us=.. median_driver_update_us=..   at stop */
static unsigned long long med_ull(unsigned long long* v, int n) {
    if (n <= 0) return 0;
    qsort(v, (size_t)n, sizeof *v, cmp_ull);
    return v[n / 2];
}
static int clk_loop(FILE* o, nvmlDevice_t h, long clk_us) {
    enum { CAP = 4096 };
    static unsigned long long call_ns[CAP], drv_dt[CAP];
    int ncall = 0, ndrv = 0;
    unsigned long long polls = 0, changes = 0, last_drv = 0, last_hb = 0, last_ts = 0;
    unsigned last_mhz = 0;
    unsigned long long last_rs = ~0ull;
    const unsigned long long t0 = mono_ns(), step = (unsigned long long)clk_us * 1000ull;
    unsigned long long next = t0;
    while (!g_stop) {
        const unsigned long long a = mono_ns();
        unsigned mhz = 0; unsigned long long rs = 0;
        nvmlReturn_t r1 = nvmlDeviceGetClockInfo(h, NVML_CLOCK_SM, &mhz);
        nvmlReturn_t r2 = nvmlDeviceGetCurrentClocksEventReasons(h, &rs);
        const unsigned long long b = mono_ns();
        if (r1 != NVML_SUCCESS || r2 != NVML_SUCCESS) {
            fprintf(o, "ERR %llu 0 clk %llu %s\n", now_ns(), b, nvmlErrorString(r1 != NVML_SUCCESS ? r1 : r2));
            return 4;
        }
        ++polls;
        call_ns[ncall++ % CAP] = b - a;
        if (mhz != last_mhz || rs != last_rs) {
            fprintf(o, "CLK %llu %u 0x%llx\n", b, mhz, rs);
            if (polls > 1) ++changes;
            last_mhz = mhz; last_rs = rs;
        }
        if (b - last_hb >= 100000000ull) { fprintf(o, "CLKHB %llu %llu\n", b, polls); last_hb = b; }
        if (b - last_drv >= 1000000000ull) {
            nvmlValueType_t vt; unsigned n = 0;
            if (nvmlDeviceGetSamples(h, NVML_PROCESSOR_CLK_SAMPLES, last_ts, &vt, &n, NULL) == NVML_SUCCESS && n > 0) {
                nvmlSample_t* s = (nvmlSample_t*)malloc(n * sizeof *s);
                if (s && nvmlDeviceGetSamples(h, NVML_PROCESSOR_CLK_SAMPLES, last_ts, &vt, &n, s) == NVML_SUCCESS) {
                    unsigned long long d[256]; int nd = 0;
                    for (unsigned k = 1; k < n && nd < 256; ++k)
                        if (s[k].timeStamp > s[k - 1].timeStamp) d[nd++] = s[k].timeStamp - s[k - 1].timeStamp;
                    for (int k = 0; k < nd; ++k) drv_dt[ndrv++ % CAP] = d[k];
                    if (n) last_ts = s[n - 1].timeStamp;
                    fprintf(o, "CLKDRV %llu %u %llu\n", b, n, med_ull(d, nd));
                }
                free(s);
            }
            last_drv = b;
        }
        next += step;
        unsigned long long t = mono_ns();
        if (next <= t) next = t;
        else {
            struct timespec d = {(time_t)((next - t) / 1000000000ull), (long)((next - t) % 1000000000ull)};
            while (nanosleep(&d, &d) != 0 && errno == EINTR && !g_stop) { }
        }
    }
    const double secs = (double)(mono_ns() - t0) / 1e9;
    const int nc = ncall < CAP ? ncall : CAP, nd = ndrv < CAP ? ndrv : CAP;
    fprintf(o, "CLK_STATS polls=%llu changes=%llu change_rate_hz=%.3f median_call_us=%.1f median_driver_update_us=%.0f\n",
            polls, changes, secs > 0 ? (double)changes / secs : 0.0, med_ull(call_ns, nc) / 1e3, (double)med_ull(drv_dt, nd));
    fprintf(o, "STOP %llu %llu\n", now_ns(), mono_ns());
    fflush(o);
    return 0;
}

int main(int argc, char** argv) {
    const char* out = NULL;
    const char* gl = NULL;
    long interval_ms = 100, clk_us = 0;
    int probe = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--clk-us") && i + 1 < argc) clk_us = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--interval-ms") && i + 1 < argc) interval_ms = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--gpus") && i + 1 < argc) gl = argv[++i];
        else if (!strcmp(argv[i], "--probe")) probe = 1;
        else if (!strcmp(argv[i], "--now-mono")) { printf("%llu\n", mono_ns()); return 0; }   /* the runner's clock */
        else { fprintf(stderr, "gpuwatch: bad argument %s\n", argv[i]); return 2; }
    }
    if (!probe && !out) { fprintf(stderr, "gpuwatch: --out FILE required\n"); return 2; }
    if (interval_ms < 10) interval_ms = 10;

    FILE* o = probe ? stdout : fopen(out, "a");
    if (!o) { fprintf(stderr, "gpuwatch: cannot open %s: %s\n", out, strerror(errno)); return 2; }
    setvbuf(o, NULL, _IOLBF, 0);

    nvmlReturn_t r = nvmlInit_v2();
    if (r != NVML_SUCCESS) {
        fprintf(o, "ERR %llu -1 nvmlInit %llu %s\n", now_ns(), mono_ns(), nvmlErrorString(r));
        fprintf(stderr, "gpuwatch: cannot open NVML: %s\n", nvmlErrorString(r));
        return 3;
    }
    char drv[96] = "?", nv[96] = "?";
    nvmlSystemGetDriverVersion(drv, sizeof drv);
    nvmlSystemGetNVMLVersion(nv, sizeof nv);
    unsigned ndev = 0;
    nvmlDeviceGetCount_v2(&ndev);

    static struct Gpu G[MAXG];
    int ng = 0;
    if (gl && *gl) {
        char* s = strdup(gl);
        for (char* t = strtok(s, ","); t && ng < MAXG; t = strtok(NULL, ",")) G[ng++].idx = atoi(t);
        free(s);
    } else {
        for (unsigned i = 0; i < ndev && ng < MAXG; ++i) G[ng++].idx = (int)i;
    }
    fprintf(o, "START %llu driver=%s nvml=%s devices=%u interval_ms=%ld pid=%d uid=%ld mono=%llu\n", now_ns(), drv, nv,
            ndev, interval_ms, (int)getpid(), (long)getuid(), mono_ns());
    for (int k = 0; k < ng; ++k) {
        struct Gpu* g = &G[k];
        g->cap = 64; g->buf = calloc(g->cap, sizeof *g->buf);
        g->pcap = 64; g->pinfo = calloc(g->pcap, sizeof *g->pinfo);
        r = nvmlDeviceGetHandleByIndex_v2((unsigned)g->idx, &g->h);
        if (r != NVML_SUCCESS) {
            fprintf(o, "ERR %llu %d handle %llu %s\n", now_ns(), g->idx, mono_ns(), nvmlErrorString(r));
            continue;
        }
        if (nvmlDeviceGetUUID(g->h, g->uuid, sizeof g->uuid) != NVML_SUCCESS) strcpy(g->uuid, "?");
        char name[96] = "?";
        nvmlDeviceGetName(g->h, name, sizeof name);
        g->ok = 1;
        fprintf(o, "GPU %d %s %s\n", g->idx, g->uuid, name);
    }
    if (probe) {
        int bad = 0;
        for (int k = 0; k < ng; ++k) {
            struct Gpu* g = &G[k];
            if (!g->ok) { bad = 1; continue; }
            unsigned n = g->cap, c = g->pcap;
            nvmlReturn_t ru = nvmlDeviceGetProcessUtilization(g->h, g->buf, &n, 0);
            nvmlReturn_t rr = nvmlDeviceGetComputeRunningProcesses(g->h, &c, g->pinfo);
            int ok_u = ru == NVML_SUCCESS || ru == NVML_ERROR_NOT_FOUND || ru == NVML_ERROR_INSUFFICIENT_SIZE;
            int ok_r = rr == NVML_SUCCESS || rr == NVML_ERROR_INSUFFICIENT_SIZE;
            fprintf(o, "PROBE gpu %d procutil=%s resident=%s\n", g->idx, nvmlErrorString(ru), nvmlErrorString(rr));
            if (!ok_u || !ok_r) bad = 1;
        }
        fprintf(o, "PROBE %s driver=%s nvml=%s\n", bad ? "UNSUPPORTED" : "OK", drv, nv);
        nvmlShutdown();
        return bad ? 4 : 0;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_term;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    if (clk_us > 0) {   /* T1: clock-only mode on the first listed GPU */
        if (clk_us < 100) clk_us = 100;
        if (ng < 1 || !G[0].ok) { fprintf(o, "ERR %llu -1 clk %llu no-gpu\n", now_ns(), mono_ns()); return 4; }
        fprintf(o, "CLKSTART gpu=%d uuid=%s clk_us=%ld\n", G[0].idx, G[0].uuid, clk_us);
        const int rc = clk_loop(o, G[0].h, clk_us);
        nvmlShutdown();
        return rc;
    }
    /* the polling schedule runs on the monotonic clock too, so a wall step neither bursts nor stalls it */
    const unsigned long long t0 = mono_ns(), step = (unsigned long long)interval_ms * 1000000ull;
    unsigned long long next = t0, last_res = 0;
    int first_res = 1;
    while (!g_stop) {
        const unsigned long long wall = now_ns(), mono = mono_ns();
        const int do_res = first_res || mono - last_res >= 1000000000ull;
        for (int k = 0; k < ng; ++k) {
            struct Gpu* g = &G[k];
            if (!g->ok) continue;
            poll_util(o, wall, mono, g);
            if (do_res) poll_resident(o, wall, mono, g);
            if (!g->period_logged && mono - t0 >= 10000000000ull && g->nts >= 10) log_period(o, g);
        }
        if (do_res) { last_res = mono; first_res = 0; }
        fprintf(o, "HB %llu %llu\n", wall, mono);
        next += step;
        unsigned long long t = mono_ns();
        if (next <= t) next = t;   /* fell behind: no burst of catch-up polls */
        else {
            struct timespec d = {(time_t)((next - t) / 1000000000ull), (long)((next - t) % 1000000000ull)};
            while (nanosleep(&d, &d) != 0 && errno == EINTR && !g_stop) { }
        }
    }
    fprintf(o, "STOP %llu %llu\n", now_ns(), mono_ns());
    fflush(o);
    nvmlShutdown();
    return 0;
}
