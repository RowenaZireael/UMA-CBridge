#include "../common/fastuma_protocol.h"

static void read_orca_input(const char *path, char *xyz_path, size_t xyz_path_size,
                            int *charge, int *mult, int *want_gradient, int *want_hessian) {
    FILE *f = fopen(path, "r");
    if (!f) die_errno("open ORCA wrapper input failed");
    char line[4096];

    if (!fgets(line, sizeof(line), f)) die("missing xyz filename");
    snprintf(xyz_path, xyz_path_size, "%s", strip_comment(line));
    if (!fgets(line, sizeof(line), f)) die("missing charge");
    *charge = atoi(strip_comment(line));
    if (!fgets(line, sizeof(line), f)) die("missing multiplicity");
    *mult = atoi(strip_comment(line));
    if (!fgets(line, sizeof(line), f)) die("missing ncores");
    if (!fgets(line, sizeof(line), f)) die("missing gradient flag");
    const char *flag = strip_comment(line);
    if (strcmp(flag, "0") && strcmp(flag, "1")) die("invalid ORCA gradient flag");
    *want_gradient = (*flag == '1');

    // ORCA 7 can leave the optional point-charge slot blank before the Hessian flag.
    *want_hessian = 0;
    int saw_hessian_flag = 0;
    while (fgets(line, sizeof(line), f)) {
        flag = strip_comment(line);
        if (!*flag) continue;
        if (strcmp(flag, "0") && strcmp(flag, "1"))
            die("expected a 0/1 Hessian flag; UMA does not support external point charges");
        if (saw_hessian_flag) die("unexpected field after ORCA Hessian flag");
        *want_hessian = (*flag == '1');
        saw_hessian_flag = 1;
    }
    if (ferror(f)) die_errno("read ORCA wrapper input failed");
    if (fclose(f) != 0) die_errno("close file failed");
}

static void read_xyz(const char *path, uint32_t *natoms, uint16_t **atomic_numbers, float **positions) {
    FILE *f = fopen(path, "r");
    if (!f) die_errno("open xyz failed");
    char line[4096];
    if (!fgets(line, sizeof(line), f)) die("empty xyz");
    int n = atoi(line);
    if (n <= 0 || (uint32_t)n > FASTUMA_MAX_ATOMS) die("bad atom count in xyz");
    if (!fgets(line, sizeof(line), f)) die("missing xyz comment");

    uint16_t *atomic_nums = (uint16_t *)calloc((size_t)n, sizeof(uint16_t));
    float *pos = (float *)calloc((size_t)n * 3u, sizeof(float));
    if (!atomic_nums || !pos) die_errno("calloc xyz arrays failed");

    for (int i = 0; i < n; i++) {
        char sym[16];
        double x, y, coord_z;
        if (!fgets(line, sizeof(line), f)) die("short xyz");
        if (sscanf(line, "%15s %lf %lf %lf", sym, &x, &y, &coord_z) != 4) die("bad xyz atom line");
        int atomic_number = atomic_number_from_symbol(sym);
        if (!atomic_number) die("unsupported element symbol in xyz");
        atomic_nums[i] = (uint16_t)atomic_number;
        pos[3 * i + 0] = (float)x;
        pos[3 * i + 1] = (float)y;
        pos[3 * i + 2] = (float)coord_z;
    }
    if (fclose(f) != 0) die_errno("close file failed");
    *natoms = (uint32_t)n;
    *atomic_numbers = atomic_nums;
    *positions = pos;
}

static void output_name(const char *xyz_path, const char *extension, char *out, size_t out_size) {
    const char *base = strrchr(xyz_path, '/');
    base = base ? base + 1 : xyz_path;
    const char *dot = strrchr(base, '.');
    int stem_len = (int)(dot ? (size_t)(dot - base) : strlen(base));
    int copied = snprintf(out, out_size, "%.*s%s", stem_len, base, extension);
    if (copied < 0 || (size_t)copied >= out_size) die("ORCA output filename too long");
}

static void write_engrad(const char *path, uint32_t natoms, double energy, const double *gradient) {
    FILE *f = fopen(path, "w");
    if (!f) die_errno("write engrad failed");
    fprintf(f, "#\n# Number of atoms\n#\n%u\n", natoms);
    fprintf(f, "#\n# Total energy [Eh]\n#\n%.12e\n", energy);
    if (gradient) {
        fprintf(f, "#\n# Gradient [Eh/Bohr] A1X, A1Y, A1Z, A2X, ...\n#\n");
        for (uint32_t i = 0; i < 3u * natoms; i++) {
            fprintf(f, " %.12e\n", gradient[i]);
        }
    }
    if (ferror(f) || fclose(f) != 0) die_errno("write engrad failed");
}

static void write_hessian(const char *path, uint32_t dim, const double *lower) {
    FILE *f = fopen(path, "w");
    if (!f) die_errno("open Hessian output failed");
    fprintf(f, "$orca_hessian_file\n\n$hessian\n%u\n", dim);
    for (uint32_t first = 0; first < dim; first += 5) {
        uint32_t end = first + 5 < dim ? first + 5 : dim;
        fprintf(f, "%6s", "");
        for (uint32_t col = first; col < end; col++) fprintf(f, " %22u", col);
        fputc('\n', f);
        for (uint32_t row = 0; row < dim; row++) {
            fprintf(f, "%6u", row);
            for (uint32_t col = first; col < end; col++) {
                // FastUMA packs the lower triangle row by row, already in Eh/Bohr^2.
                size_t hi = row >= col ? row : col;
                size_t lo = row >= col ? col : row;
                fprintf(f, " %22.15e", lower[hi * (hi + 1) / 2 + lo]);
            }
            fputc('\n', f);
        }
    }
    fputs("\n$end\n", f);
    if (ferror(f) || fclose(f) != 0) die_errno("write Hessian failed");
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: orca_uma ORCA_INPUT_FILE");

    char xyz_path[4096];
    int charge, mult, want_gradient, want_hessian;
    read_orca_input(argv[1], xyz_path, sizeof(xyz_path), &charge, &mult, &want_gradient, &want_hessian);

    uint32_t natoms = 0;
    uint16_t *atomic_numbers = NULL;
    float *positions = NULL;
    read_xyz(xyz_path, &natoms, &atomic_numbers, &positions);

    uint32_t dim = 3u * natoms;
    uint64_t packed_len = (uint64_t)dim * (dim + 1u) / 2u;
    // A Hessian reply includes the energy, gradient, and packed Hessian.
    if (want_hessian && 20u + (dim + packed_len) * sizeof(double) > FASTUMA_MAX_RESPONSE_BYTES)
        die("Hessian exceeds the FastUMA response size limit");
    const char *calc_type = want_gradient ? "force" : "energy";
    if (want_hessian) calc_type = "hessian";
    int fd = connect_fastuma();
    send_fastuma_request(fd, atomic_numbers, positions, natoms, charge, mult, calc_type);
    FastUMAResult res = recv_fastuma_response(fd);
    close(fd);

    char out_path[4096];
    if (want_gradient && res.grad_len != dim) die("gradient length mismatch");
    if (want_hessian && res.hess_len != packed_len) die("Hessian length mismatch");
    output_name(xyz_path, ".engrad", out_path, sizeof(out_path));
    write_engrad(out_path, natoms, res.energy, want_gradient ? res.gradient : NULL);
    printf("Wrote %s\n", out_path);
    if (want_hessian) {
        output_name(xyz_path, ".hess", out_path, sizeof(out_path));
        write_hessian(out_path, dim, res.hessian_lower);
        printf("Wrote %s\n", out_path);
    }
    printf("SCF Done:  E(UMA) =  %.15g     A.U.\n", res.energy);

    free(atomic_numbers);
    free(positions);
    free_fastuma_result(&res);
    return 0;
}
