/* Classical Sudoku solver used only to LABEL benchmark puzzles and to measure difficulty.
 *
 * Input  (stdin) : one puzzle per line, 81 chars, '.' or '0' for blanks; lines starting with
 *                  '#' and blank lines are skipped.
 * Output (stdout): "<puzzle> <solution> <guesses> <no_guess>" per puzzle, where
 *                  guesses  = number of branching decisions made by depth-first search with
 *                             naked+hidden-single propagation and fewest-candidates ordering,
 *                  no_guess = 1 if propagation alone solves the puzzle.
 * Unsolvable puzzles print a solution of 81 '0's.
 * Build: gcc -O2 -o sudoku_solver sudoku_solver.c
 */
#include <stdio.h>
#include <string.h>

static int GROUPS[27][9];       /* 9 rows, 9 cols, 9 boxes */
static int CELL_GROUPS[81][3];
static long guesses;

static void init(void) {
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++) {
            GROUPS[i][j] = i * 9 + j;                       /* row i */
            GROUPS[9 + i][j] = j * 9 + i;                   /* col i */
            int br = (i / 3) * 3, bc = (i % 3) * 3;
            GROUPS[18 + i][j] = (br + j / 3) * 9 + bc + j % 3; /* box i */
        }
    for (int c = 0; c < 81; c++) {
        CELL_GROUPS[c][0] = c / 9;
        CELL_GROUPS[c][1] = 9 + c % 9;
        CELL_GROUPS[c][2] = 18 + (c / 27) * 3 + (c % 9) / 3;
    }
}

static int popcount(int x) { return __builtin_popcount(x); }

/* assign digit bit d to cell c: eliminate from peers. returns 0 on contradiction */
static int assign(int *cand, int c, int d);

static int eliminate(int *cand, int c, int d) {
    if (!(cand[c] & d)) return 1;
    cand[c] &= ~d;
    if (cand[c] == 0) return 0;
    if (popcount(cand[c]) == 1) {
        int v = cand[c];
        for (int g = 0; g < 3; g++) {
            int *grp = GROUPS[CELL_GROUPS[c][g]];
            for (int k = 0; k < 9; k++)
                if (grp[k] != c && !eliminate(cand, grp[k], v)) return 0;
        }
    }
    /* hidden single: digit d now has one place in one of c's groups */
    for (int g = 0; g < 3; g++) {
        int *grp = GROUPS[CELL_GROUPS[c][g]];
        int n = 0, where = -1;
        for (int k = 0; k < 9; k++)
            if (cand[grp[k]] & d) { n++; where = grp[k]; }
        if (n == 0) return 0;
        if (n == 1 && popcount(cand[where]) > 1 && !assign(cand, where, d)) return 0;
    }
    return 1;
}

static int assign(int *cand, int c, int d) {
    int others = cand[c] & ~d;
    for (int b = 1; b <= 256; b <<= 1)
        if ((others & b) && !eliminate(cand, c, b)) return 0;
    return 1;
}

static int search(int *cand, int *out) {
    int best = -1, bestn = 10;
    for (int c = 0; c < 81; c++) {
        int n = popcount(cand[c]);
        if (n == 0) return 0;
        if (n > 1 && n < bestn) { bestn = n; best = c; }
    }
    if (best < 0) { memcpy(out, cand, sizeof(int) * 81); return 1; }
    for (int b = 1; b <= 256; b <<= 1) {
        if (!(cand[best] & b)) continue;
        guesses++;
        int copy[81];
        memcpy(copy, cand, sizeof(copy));
        if (assign(copy, best, b) && search(copy, out)) return 1;
    }
    return 0;
}

int main(void) {
    init();
    char line[512];
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if ((int)strlen(line) < 81) continue;
        int cand[81];
        for (int c = 0; c < 81; c++) cand[c] = 511;
        int ok = 1;
        for (int c = 0; c < 81 && ok; c++) {
            char ch = line[c];
            if (ch >= '1' && ch <= '9') ok = assign(cand, c, 1 << (ch - '1'));
        }
        int solved_by_logic = ok;
        for (int c = 0; c < 81 && solved_by_logic; c++)
            if (popcount(cand[c]) != 1) solved_by_logic = 0;
        guesses = 0;
        int out[81];
        int found = ok && search(cand, out);
        char sol[82];
        for (int c = 0; c < 81; c++) {
            if (!found) { sol[c] = '0'; continue; }
            int v = out[c], d = 0;
            while (v >>= 1) d++;
            sol[c] = (char)('1' + d);
        }
        sol[81] = 0;
        line[81] = 0;
        for (int c = 0; c < 81; c++) if (line[c] == '0') line[c] = '.';
        printf("%s %s %ld %d\n", line, sol, guesses, solved_by_logic);
    }
    return 0;
}
