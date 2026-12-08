"""Small helpers for writing readable Excel files (right-to-left sheets, clear headers)."""
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="DDE6ED")


def write_sheet(wb, title, df, widths=None, formats=None, rtl=True, note=None):
    """One table per sheet. widths / formats: {column name: value}. note: a line of text above the table."""
    ws = wb.create_sheet(title[:31])
    ws.sheet_view.rightToLeft = rtl
    top = 1
    if note:
        ws.cell(row=1, column=1, value=note).font = Font(name=FONT, italic=True, color="555555")
        top = 3
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=top, column=j, value=str(col))
        c.font = Font(name=FONT, bold=True)
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for i, row in enumerate(df.itertuples(index=False), top + 1):
        for j, v in enumerate(row, 1):
            if v is not None and not isinstance(v, (str, int, float, bool)):
                v = v.item() if hasattr(v, "item") else str(v)
            if isinstance(v, float) and v != v:                      # NaN -> empty cell
                v = None
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            fmt = (formats or {}).get(df.columns[j - 1])
            if fmt and isinstance(v, (int, float)):
                c.number_format = fmt
    for j, col in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(col, 16)
    ws.row_dimensions[top].height = 42
    ws.freeze_panes = ws.cell(row=top + 1, column=1)
    return ws
