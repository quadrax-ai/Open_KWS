/*
 * Open_KWS Pure-C99 Frontend, Pinyin Tokenizer & Streaming CTC Decoder
 * Apache-2.0 License
 */
#include "open_kws_c.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NEG_INF (-1e4f)

/* ============================================================================
 * 1. Radix-2 Iterative FFT (N = 512) & 40-dim PSF logFbank Frontend
 * ============================================================================ */

static void fft_512(float *re, float *im) {
    const int N = OPEN_KWS_NFFT;
    /* Bit-reversal permutation */
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    /* Butterfly stages */
    for (int len = 2; len <= N; len <<= 1) {
        double ang = -2.0 * M_PI / (double)len;
        float wlen_r = (float)cos(ang);
        float wlen_i = (float)sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; ++j) {
                int u = i + j;
                int v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

static double hz2mel(double hz) {
    return 2595.0 * log10(1.0 + hz / 700.0);
}

static double mel2hz(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

void open_kws_frontend_init(OpenKwsFrontend *fe) {
    memset(fe, 0, sizeof(*fe));
    fe->preemph = 0.97f;

    const double low_mel = hz2mel(0.0);
    const double high_mel = hz2mel((double)OPEN_KWS_SR / 2.0);
    int bins[OPEN_KWS_NFILT + 2];
    for (int i = 0; i < OPEN_KWS_NFILT + 2; ++i) {
        double m = low_mel + (high_mel - low_mel) * (double)i / (double)(OPEN_KWS_NFILT + 1);
        double hz = mel2hz(m);
        bins[i] = (int)floor(((double)OPEN_KWS_NFFT + 1.0) * hz / (double)OPEN_KWS_SR);
        if (bins[i] < 0) bins[i] = 0;
        if (bins[i] >= OPEN_KWS_NBIN) bins[i] = OPEN_KWS_NBIN - 1;
    }

    for (int j = 0; j < OPEN_KWS_NFILT; ++j) {
        int b0 = bins[j], b1 = bins[j + 1], b2 = bins[j + 2];
        float *row = fe->mel_fb + j * OPEN_KWS_NBIN;
        if (b1 > b0) {
            for (int i = b0; i < b1; ++i) {
                row[i] = (float)((double)(i - b0) / (double)(b1 - b0));
            }
        }
        if (b2 > b1) {
            for (int i = b1; i < b2; ++i) {
                row[i] = (float)((double)(b2 - i) / (double)(b2 - b1));
            }
        }
    }
}

int open_kws_num_frames(int num_samples) {
    if (num_samples <= 0) return 0;
    if (num_samples <= OPEN_KWS_WIN_LEN) return 1;
    int rem = num_samples - OPEN_KWS_WIN_LEN;
    return 1 + (rem + OPEN_KWS_WIN_STEP - 1) / OPEN_KWS_WIN_STEP;
}

int open_kws_extract_logfbank(
    const OpenKwsFrontend *fe,
    const float *wav,
    int num_samples,
    float *out_feats
) {
    if (num_samples <= 0) return 0;
    const int T = open_kws_num_frames(num_samples);
    const int padlen = (T - 1) * OPEN_KWS_WIN_STEP + OPEN_KWS_WIN_LEN;
    const int alloc_len = (padlen > num_samples) ? padlen : num_samples;

    float *pre = (float *)calloc((size_t)alloc_len, sizeof(float));
    if (!pre) return -1;
    pre[0] = wav[0];
    for (int i = 1; i < num_samples; ++i) {
        pre[i] = wav[i] - fe->preemph * wav[i - 1];
    }

    float re[OPEN_KWS_NFFT];
    float im[OPEN_KWS_NFFT];
    float pspec[OPEN_KWS_NBIN];
    const float inv_nfft = 1.0f / (float)OPEN_KWS_NFFT;
    const float eps = 2.220446049250313e-16f;

    for (int t = 0; t < T; ++t) {
        const float *frame = pre + t * OPEN_KWS_WIN_STEP;
        memcpy(re, frame, OPEN_KWS_WIN_LEN * sizeof(float));
        memset(re + OPEN_KWS_WIN_LEN, 0, (OPEN_KWS_NFFT - OPEN_KWS_WIN_LEN) * sizeof(float));
        memset(im, 0, sizeof(im));

        fft_512(re, im);

        for (int b = 0; b < OPEN_KWS_NBIN; ++b) {
            pspec[b] = (re[b] * re[b] + im[b] * im[b]) * inv_nfft;
        }

        float *out_row = out_feats + t * OPEN_KWS_NFILT;
        for (int j = 0; j < OPEN_KWS_NFILT; ++j) {
            const float *fb_row = fe->mel_fb + j * OPEN_KWS_NBIN;
            float sum = 0.0f;
            for (int b = 0; b < OPEN_KWS_NBIN; ++b) {
                sum += pspec[b] * fb_row[b];
            }
            if (sum < eps) sum = eps;
            out_row[j] = logf(sum);
        }
    }

    free(pre);
    return T;
}

/* ============================================================================
 * 2. 58-class Toneless Mandarin Pinyin Tokenizer
 * ============================================================================ */

static const char *const kTokens[OPEN_KWS_VOCAB_SIZE] = {
    "<blank>",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
    "a", "o", "e", "i", "u", "v",
    "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
    "ia", "ie", "iao", "iou", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "uei", "uan", "uen", "uang", "ueng", "ong",
    "ve", "van", "vn"
};

static const char *const kInitialsByLen[21] = {
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "r", "z", "c", "s"
};

static int find_token_id(const char *tok) {
    for (int i = 1; i < OPEN_KWS_VOCAB_SIZE; ++i) {
        if (strcmp(kTokens[i], tok) == 0) return i;
    }
    return -1;
}

static const char *map_y_final(const char *rest) {
    static const char *const pairs[][2] = {
        {"i", "i"}, {"a", "ia"}, {"e", "ie"}, {"ao", "iao"}, {"ou", "iou"},
        {"an", "ian"}, {"in", "in"}, {"ang", "iang"}, {"ing", "ing"},
        {"ong", "iong"}, {"u", "v"}, {"ue", "ve"}, {"uan", "van"}, {"un", "vn"}
    };
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
        if (strcmp(rest, pairs[i][0]) == 0) return pairs[i][1];
    }
    return NULL;
}

static const char *map_w_final(const char *rest) {
    static const char *const pairs[][2] = {
        {"u", "u"}, {"a", "ua"}, {"o", "uo"}, {"ai", "uai"}, {"ei", "uei"},
        {"an", "uan"}, {"en", "uen"}, {"ang", "uang"}, {"eng", "ueng"}
    };
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
        if (strcmp(rest, pairs[i][0]) == 0) return pairs[i][1];
    }
    return NULL;
}

static const char *map_final_alias(const char *rest) {
    if (strcmp(rest, "iu") == 0) return "iou";
    if (strcmp(rest, "ui") == 0) return "uei";
    if (strcmp(rest, "un") == 0) return "uen";
    if (strcmp(rest, "ue") == 0) return "ve";
    return rest;
}

int open_kws_pinyin_to_tokens(const char *pinyin, int *out_tokens, int max_tokens) {
    if (!pinyin || !out_tokens || max_tokens <= 0) return -1;
    int count = 0;
    const char *p = pinyin;

    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == '\'' || *p == '-' || *p == ',')) ++p;
        if (!*p) break;

        char syl[32];
        int n = 0;
        while (*p && !isspace((unsigned char)*p) && *p != '\'' && *p != '-' && *p != ',') {
            char c = (char)tolower((unsigned char)*p++);
            if (c >= 'a' && c <= 'z' && n < 30) {
                syl[n++] = c;
            }
        }
        syl[n] = '\0';
        if (n == 0) continue;

        const char *ini = NULL;
        char fin_buf[32];
        const char *fin = NULL;

        if ((syl[0] == 'y' || syl[0] == 'w') && n > 1) {
            fin = (syl[0] == 'y') ? map_y_final(syl + 1) : map_w_final(syl + 1);
            if (!fin) return -1;
        } else {
            for (int i = 0; i < 21; ++i) {
                size_t ilen = strlen(kInitialsByLen[i]);
                if (strncmp(syl, kInitialsByLen[i], ilen) == 0) {
                    ini = kInitialsByLen[i];
                    const char *rest = syl + ilen;
                    if (!*rest) return -1;
                    strncpy(fin_buf, rest, sizeof(fin_buf) - 1);
                    fin_buf[sizeof(fin_buf) - 1] = '\0';
                    if ((strcmp(ini, "j") == 0 || strcmp(ini, "q") == 0 || strcmp(ini, "x") == 0) &&
                        fin_buf[0] == 'u') {
                        fin_buf[0] = 'v';
                    } else if ((strcmp(ini, "n") == 0 || strcmp(ini, "l") == 0) &&
                               strcmp(fin_buf, "ue") == 0) {
                        strcpy(fin_buf, "ve");
                    }
                    fin = map_final_alias(fin_buf);
                    break;
                }
            }
            if (!ini) {
                fin = map_final_alias(syl);
            }
        }

        if (ini) {
            int tid = find_token_id(ini);
            if (tid < 0 || count >= max_tokens) return -1;
            out_tokens[count++] = tid;
        }
        int fid = find_token_id(fin);
        if (fid < 0 || count >= max_tokens) return -1;
        out_tokens[count++] = fid;
    }

    return count;
}

float open_kws_fast_threshold(int num_tokens, const char *fa_level) {
    static const int keys[4] = {4, 6, 8, 10};
    static const float t02[4] = {-0.227f, -2.065f, -2.374f, -2.374f};
    static const float t10[4] = {-1.119f, -2.422f, -2.602f, -2.602f};
    static const float t30[4] = {-1.421f, -2.765f, -2.849f, -2.849f};
    const float *vals = t10;
    if (fa_level && strcmp(fa_level, "0.2") == 0) vals = t02;
    else if (fa_level && strcmp(fa_level, "3.0") == 0) vals = t30;

    if (num_tokens <= keys[0]) return vals[0];
    if (num_tokens >= keys[3]) return vals[3];
    for (int i = 0; i < 3; ++i) {
        if (num_tokens >= keys[i] && num_tokens <= keys[i + 1]) {
            float ratio = (float)(num_tokens - keys[i]) / (float)(keys[i + 1] - keys[i]);
            return vals[i] + ratio * (vals[i + 1] - vals[i]);
        }
    }
    return vals[3];
}

/* ============================================================================
 * 3. History-Independent Streaming CTC `sum` Decoder
 * ============================================================================ */

static inline float logaddexpf_safe(float a, float b) {
    if (a <= NEG_INF && b <= NEG_INF) return NEG_INF;
    float m = (a > b) ? a : b;
    float d = fabsf(a - b);
    if (d > 20.0f) return m;
    return m + log1pf(expf(-d));
}

int open_kws_kw_init(
    OpenKwsKeywordState *kw,
    const char *name,
    const int *tokens,
    int num_tokens,
    float threshold,
    float fps
) {
    if (!kw || !tokens || num_tokens <= 0 || num_tokens > OPEN_KWS_MAX_TOKENS) return -1;
    memset(kw, 0, sizeof(*kw));
    if (name) {
        strncpy(kw->name, name, sizeof(kw->name) - 1);
    }
    kw->L = num_tokens;
    kw->S = 2 * num_tokens + 1;
    kw->threshold = threshold;

    for (int s = 0; s < kw->S; ++s) {
        kw->ext[s] = (s % 2 == 1) ? tokens[s / 2] : 0;
        kw->skip[s] = 0;
    }
    kw->skip[1] = 1;
    for (int s = 2; s < kw->S; ++s) {
        if (kw->ext[s] != 0 && kw->ext[s] != kw->ext[s - 2]) {
            kw->skip[s] = 1;
        }
    }

    int m1 = kw->L / 2 + 1;
    int m2 = (int)(0.06f * fps * (float)kw->L);
    kw->min_f = (m1 > m2) ? m1 : m2;
    kw->max_f = (int)(fps * (0.35f * (float)kw->L + 0.6f));
    open_kws_kw_reset(kw);
    return 0;
}

void open_kws_kw_reset(OpenKwsKeywordState *kw) {
    for (int s = 0; s < kw->S; ++s) {
        kw->r[s] = NEG_INF;
        kw->st[s] = 0;
    }
    kw->last_fire = -1000000000;
}

float open_kws_kw_step(OpenKwsKeywordState *kw, const float *log_probs_58, int t) {
    /* Compute filler = logsumexp(log_probs_58) for numerical safety */
    float m_lp = log_probs_58[0];
    for (int i = 1; i < OPEN_KWS_VOCAB_SIZE; ++i) {
        if (log_probs_58[i] > m_lp) m_lp = log_probs_58[i];
    }
    float sum_exp = 0.0f;
    for (int i = 0; i < OPEN_KWS_VOCAB_SIZE; ++i) {
        sum_exp += expf(log_probs_58[i] - m_lp);
    }
    float filler = m_lp + logf(sum_exp);

    const int S = kw->S;
    float new_r[OPEN_KWS_MAX_STATES];
    int new_st[OPEN_KWS_MAX_STATES];

    for (int s = 0; s < S; ++s) {
        float em = log_probs_58[kw->ext[s]] - filler;
        float r0 = kw->r[s];
        int st0 = kw->st[s];

        float c1 = (s == 0) ? 0.0f : kw->r[s - 1];
        int s1 = (s == 0 || s == 1) ? t : kw->st[s - 1];

        float c2 = NEG_INF;
        int s2 = t;
        if (kw->skip[s]) {
            if (s == 1) {
                c2 = 0.0f;
                s2 = t;
            } else if (s >= 2) {
                c2 = kw->r[s - 2];
                s2 = kw->st[s - 2];
            }
        }

        int m01 = (c1 > r0);
        float b01 = m01 ? c1 : r0;
        int st01 = m01 ? s1 : st0;
        int m2 = (c2 > b01);
        new_st[s] = m2 ? s2 : st01;

        float best = logaddexpf_safe(logaddexpf_safe(r0, c1), c2);
        float val = best + em;
        new_r[s] = (val > NEG_INF) ? val : NEG_INF;
    }

    memcpy(kw->r, new_r, (size_t)S * sizeof(float));
    memcpy(kw->st, new_st, (size_t)S * sizeof(int));

    float a = kw->r[S - 1];
    float b = kw->r[S - 2];
    float sc = logaddexpf_safe(a, b) / (float)kw->L;
    int st_end = (b > a) ? kw->st[S - 2] : kw->st[S - 1];
    int dur = (t + 1) - st_end;
    if (dur >= kw->min_f && dur <= kw->max_f) {
        return sc;
    }
    return NEG_INF;
}

int open_kws_detect_seq(
    OpenKwsKeywordState *kws,
    int num_kws,
    const float *log_probs,
    int T,
    float fps,
    float refractory_sec,
    OpenKwsHit *out_hits,
    int max_hits
) {
    const int refr_frames = (int)lroundf(refractory_sec * fps);
    for (int k = 0; k < num_kws; ++k) {
        open_kws_kw_reset(&kws[k]);
    }

    int n_hits = 0;
    for (int t = 0; t < T; ++t) {
        const float *lp = log_probs + t * OPEN_KWS_VOCAB_SIZE;
        int best_k = -1;
        float best_margin = 0.0f;
        float best_score = NEG_INF;

        for (int k = 0; k < num_kws; ++k) {
            float sc = open_kws_kw_step(&kws[k], lp, t);
            if (t - kws[k].last_fire < refr_frames) continue;
            float margin = sc - kws[k].threshold;
            if (margin >= 0.0f && (best_k < 0 || margin > best_margin)) {
                best_k = k;
                best_margin = margin;
                best_score = sc;
            }
        }

        if (best_k >= 0) {
            kws[best_k].last_fire = t;
            if (out_hits && n_hits < max_hits) {
                out_hits[n_hits].kw_index = best_k;
                out_hits[n_hits].name = kws[best_k].name;
                out_hits[n_hits].frame = t;
                out_hits[n_hits].time_sec = (float)t / fps;
                out_hits[n_hits].score = best_score;
                out_hits[n_hits].threshold = kws[best_k].threshold;
                n_hits++;
            }
        }
    }
    return n_hits;
}
