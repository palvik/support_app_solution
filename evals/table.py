"""Plain-text tables for the terminal: rows are dicts, columns are their keys. No pandas needed."""


def text_table(rows: list[dict], columns: list[str] | None = None) -> str:
    if not rows:
        return '(no rows)'
    columns = columns or list(rows[0])
    cells = [[_cell(row.get(col)) for col in columns] for row in rows]
    widths = [max(len(col), *(len(r[i]) for r in cells)) for i, col in enumerate(columns)]
    line = lambda values: '  '.join(v.ljust(w) for v, w in zip(values, widths)).rstrip()
    return '\n'.join([line(columns), line(['-' * w for w in widths]), *(line(r) for r in cells)])


def _cell(value) -> str:
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.4g}'
    return str(value)
