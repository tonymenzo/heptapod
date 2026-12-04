/*
 * looptools_driver.c is a part of the HEPTAPOD package.
 * Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
 * HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
 * Please respect the MCnet Guidelines, see GUIDELINES for details.
 *
 * A line-oriented front end to LoopTools (T. Hahn, feynarts.de/looptools),
 * run as a subprocess by tools/oneloop/looptools.py.
 *
 * Reads one JSON object per line on stdin:
 *
 *   {"id": 7, "family": "C", "index": 15, "args": [p1sq, p2sq, p1p2sq, m1sq, m2sq, m3sq],
 *    "args_im": [...], "mudim": 1, "delta": 0, "uvdiv": 1, "lambda": 1, "minmass": 0}
 *
 * family is A, B, C or D; index is the offset of the coefficient in
 * LoopTools' Nget set (aa0, bb1, cc12, ..., from clooptools.h). args are
 * LoopTools' arguments in its own order (squared momenta, then squared
 * masses); args_im, when present and nonzero, selects the complex-mass
 * version (AgetC, ...). The settings are optional and persist; any change
 * clears LoopTools' cache.
 *
 * Writes one JSON object per line on stdout:
 *
 *   {"id": 7, "eps": [[re, im], [re, im], [re, im]], "epsi": 0}
 *
 * eps holds the coefficients of eps^0, eps^-1 and eps^-2, read from the
 * Nget set, which carries all three whatever lambda is (LoopTools manual,
 * sect. "Ultraviolet, Infrared, and Collinear Divergences"). A malformed
 * line gives {"id": ..., "error": "..."} and the driver carries on.
 *
 * LoopTools (and FF inside it) print through Fortran unit 6, i.e. file
 * descriptor 1. So the driver moves its own output to a duplicate of fd 1
 * and points fd 1 at stderr before ltini(): nothing LoopTools prints can
 * interleave with the JSON. Before each request it writes
 * "@@heptapod-request <id>" to stderr, so a message LoopTools prints there
 * can be traced to the request (run it with GFORTRAN_UNBUFFERED_PRECONNECTED=y
 * so Fortran's output is not held back).
 */

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "clooptools.h"

#define MAXARGS 10
#define MAXLINE 65536

static FILE *out;

/* Position just after `"key":`, or NULL. Keys are not nested here, so a
 * plain search is enough. */
static const char *find_key(const char *line, const char *key) {
  char pat[64];
  snprintf(pat, sizeof pat, "\"%s\"", key);
  const char *p = strstr(line, pat);
  if (!p) return NULL;
  p += strlen(pat);
  while (isspace((unsigned char)*p)) p++;
  if (*p != ':') return NULL;
  p++;
  while (isspace((unsigned char)*p)) p++;
  return p;
}

static int get_number(const char *line, const char *key, double *val) {
  const char *p = find_key(line, key);
  if (!p) return 0;
  char *end;
  double v = strtod(p, &end);
  if (end == p) return -1;
  *val = v;
  return 1;
}

static int get_array(const char *line, const char *key, double *vals, int max) {
  const char *p = find_key(line, key);
  if (!p) return 0;
  if (*p != '[') return -1;
  p++;
  int n = 0;
  for (;;) {
    while (isspace((unsigned char)*p)) p++;
    if (*p == ']') return n;
    if (n == max) return -1;
    char *end;
    vals[n] = strtod(p, &end);
    if (end == p) return -1;
    n++;
    p = end;
    while (isspace((unsigned char)*p)) p++;
    if (*p == ',') p++;
    else if (*p != ']') return -1;
  }
}

/* The id is echoed verbatim: a number or a quoted string without quotes inside. */
static void get_id(const char *line, char *id, size_t len) {
  const char *p = find_key(line, "id");
  strcpy(id, "null");
  if (!p) return;
  size_t n = 0;
  if (*p == '"') {
    const char *q = strchr(p + 1, '"');
    if (!q) return;
    n = (size_t)(q - p) + 1;
  } else {
    while (p[n] && (isdigit((unsigned char)p[n]) || p[n] == '-')) n++;
  }
  if (n == 0 || n >= len) return;
  memcpy(id, p, n);
  id[n] = 0;
}

static void error(const char *id, const char *msg) {
  fprintf(out, "{\"id\": %s, \"error\": \"%s\"}\n", id, msg);
  fflush(out);
}

/* A number as JSON; a divergence as Python's json reads it (NaN, Infinity). */
static void jnum(char *buf, double x) {
  if (isnan(x)) strcpy(buf, "NaN");
  else if (isinf(x)) strcpy(buf, x > 0 ? "Infinity" : "-Infinity");
  else snprintf(buf, 32, "%.17g", x);
}

static double setting[5];
static const char *setting_name[5] = {"mudim", "delta", "uvdiv", "lambda", "minmass"};

static void apply_settings(const char *line) {
  int changed = 0;
  for (int i = 0; i < 5; i++) {
    double v;
    if (get_number(line, setting_name[i], &v) == 1 && v != setting[i]) {
      setting[i] = v;
      changed = 1;
      switch (i) {
        case 0: setmudim(v); break;
        case 1: setdelta(v); break;
        case 2: setuvdiv(v); break;
        case 3: setlambda(v); break;
        case 4: setminmass(v); break;
      }
    }
  }
  if (changed) clearcache();
}

int main(void) {
  int fd = dup(1);
  if (fd < 0 || dup2(2, 1) < 0) return 2;
  out = fdopen(fd, "w");
  if (!out) return 2;

  ltini();
  setting[0] = getmudim();
  setting[1] = getdelta();
  setting[2] = getuvdiv();
  setting[3] = getlambda();
  setting[4] = getminmass();

  static char line[MAXLINE];
  while (fgets(line, sizeof line, stdin)) {
    char id[128];
    get_id(line, id, sizeof id);
    if (strspn(line, " \t\r\n") == strlen(line)) continue;

    /* Mark the request on stderr, where LoopTools' own messages land, so
     * a warning ("Discrepancy in C0") can be traced to it. */
    fprintf(stderr, "@@heptapod-request %s\n", id);
    fflush(stderr);

    apply_settings(line);

    const char *fam = find_key(line, "family");
    double index;
    if (!fam || fam[0] != '"' || !strchr("ABCD", fam[1]) || fam[2] != '"') {
      error(id, "family must be A, B, C or D");
      continue;
    }
    if (get_number(line, "index", &index) != 1 || index < 0) {
      error(id, "index (the Nget offset, e.g. cc12) missing");
      continue;
    }
    double re[MAXARGS] = {0}, im[MAXARGS] = {0};
    int need = fam[1] == 'A' ? 1 : fam[1] == 'B' ? 3 : fam[1] == 'C' ? 6 : 10;
    int n = get_array(line, "args", re, MAXARGS);
    if (n != need) {
      char msg[96];
      snprintf(msg, sizeof msg, "family %c takes %d arguments, got %d", fam[1], need, n);
      error(id, msg);
      continue;
    }
    int nim = get_array(line, "args_im", im, MAXARGS);
    if (nim != 0 && nim != need) {
      error(id, "args_im must have as many entries as args");
      continue;
    }
    int cplx = 0;
    for (int i = 0; i < need; i++) cplx |= im[i] != 0;

    ComplexType z[MAXARGS];
    for (int i = 0; i < need; i++) z[i] = ToComplex2(re[i], im[i]);
    memindex m;
    switch (fam[1]) {
      case 'A': m = cplx ? AgetC(z[0]) : Aget(re[0]); break;
      case 'B': m = cplx ? BgetC(z[0], z[1], z[2]) : Bget(re[0], re[1], re[2]); break;
      case 'C': m = cplx ? CgetC(z[0], z[1], z[2], z[3], z[4], z[5])
                         : Cget(re[0], re[1], re[2], re[3], re[4], re[5]); break;
      default:  m = cplx ? DgetC(z[0], z[1], z[2], z[3], z[4], z[5], z[6], z[7], z[8], z[9])
                         : Dget(re[0], re[1], re[2], re[3], re[4], re[5], re[6], re[7], re[8], re[9]);
    }
    ComplexType v[3];
    int k = (int)index;
    for (int e = 0; e < 3; e++) {
      switch (fam[1]) {
        case 'A': v[e] = cplx ? AvalC(k + e, m) : Aval(k + e, m); break;
        case 'B': v[e] = cplx ? BvalC(k + e, m) : Bval(k + e, m); break;
        case 'C': v[e] = cplx ? CvalC(k + e, m) : Cval(k + e, m); break;
        default:  v[e] = cplx ? DvalC(k + e, m) : Dval(k + e, m);
      }
    }
    char num[6][32];
    for (int e = 0; e < 3; e++) {
      jnum(num[2 * e], (double)Re(v[e]));
      jnum(num[2 * e + 1], (double)Im(v[e]));
    }
    fprintf(out, "{\"id\": %s, \"eps\": [[%s, %s], [%s, %s], [%s, %s]], \"epsi\": %d}\n",
            id, num[0], num[1], num[2], num[3], num[4], num[5], getepsi());
    fflush(out);
  }
  fflush(stdout);
  ltexi();
  return 0;
}
