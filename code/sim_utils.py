import os
import csv
import io
import shutil


def resume_csv(outfile, header, n_sims):
    """Figure out how much of a sim_*.py grid run is already in outfile.

    Each (n, p) combo in the grid writes exactly n_sims rows in order, so the
    number of valid rows already on disk maps directly to a (combo, i)
    position to resume from. Rows are only counted if they match the header
    width, so a row left truncated by a killed job is dropped rather than
    counted as done.

    Returns (mode, combos_done, i_done, n_done):
      mode        - 'a' to append to a partial file, 'w' to start fresh
      combos_done - number of (n, p) combos already fully written
      i_done      - simulations already done within the first unfinished combo
      n_done      - total rows already present (0 if starting fresh)
    """
    n_done = 0
    if os.path.exists(outfile):
        with open(outfile, newline='') as f:
            raw = f.read()
        rows = list(csv.reader(io.StringIO(raw)))
        if rows and rows[0] == header:
            body = rows[1:]
            # La anchura no basta para detectar un corte: quitar solo el salto
            # final deja 'c1,3,x' intacto, y cortar un campo deja 'c1,3,' con
            # la anchura correcta y un campo vacio. El criterio fiable es el
            # terminador: writerow SIEMPRE lo escribe, asi que un fichero que
            # no acaba en salto de linea tiene su ultimo registro a medias.
            unterminated = bool(raw) and not raw.endswith(('\n', '\r'))
            if unterminated and body:
                body = body[:-1]
            valid = [r for r in body if len(r) == len(header)]
            n_done = len(valid)
            # Contar las filas validas no basta: la cola truncada SIGUE en el
            # fichero, y al reabrir en modo 'a' la primera fila nueva se escribe
            # pegada a ella, fusionando dos registros en uno. Esa fila fusionada
            # desplaza los campos, y como DictReader asigna por posicion puede
            # colar un valor plausible en una columna equivocada -- un entero de
            # KA leido como N contamina la media de una celda sin dar error.
            # Asi que se reescribe el fichero dejando solo las filas validas,
            # guardando antes una copia del original.
            if unterminated or len(valid) != len(rows) - 1:
                tmp = outfile + '.tmp'
                with open(tmp, 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(header)
                    w.writerows(valid)
                shutil.copy2(outfile, outfile + '.corrupt')
                os.replace(tmp, outfile)

    combos_done, i_done = divmod(n_done, n_sims)
    mode = 'a' if n_done > 0 else 'w'
    return mode, combos_done, i_done, n_done
