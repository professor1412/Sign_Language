"""Generate a small offline report using only the saved metrics."""


def chart(rows, key, title):
    points = [(row["epoch"], row[key]) for row in rows if key in row]
    peak = max(max(y for _, y in points), 1e-8)
    last = max(x for x, _ in points)
    coords = [(epoch, 45 + 340 * epoch / last, 142 - 110 * value / peak, value)
              for epoch, value in points]
    path = " ".join(f"{x},{y}" for _, x, y, _ in coords)
    # Keep the numeric labels legible even for long runs.
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="3"><title>Epoch {epoch} · {v:.3f}</title></circle>'
                   for epoch, x, y, v in coords)
    dots += "".join(f'<text x="{x}" y="{y-9}" text-anchor="middle">{v:.2f}</text>'
                    for epoch, x, y, v in coords if len(points) <= 7 or epoch == last)
    return f"""<figure><figcaption>{title}</figcaption>
    <svg viewBox="0 0 430 180" width="430" role="img" aria-label="{title}">
    <path d="M45 20 V142 H390" stroke="#94a3b8" fill="none"/>
    <polyline points="{path}" stroke="#08786e" stroke-width="2" fill="none"/>
    {dots}<text x="45" y="165">0</text><text x="200" y="165">Epoch</text>
    <text x="380" y="165">{last}</text></svg></figure>"""


def report(root, history, smoke, dev_clips, metric):
    html = """<!doctype html><meta charset="utf-8"><title>CorrNet QCFS</title>
    <style>body{font:16px system-ui;color:#173348;max-width:960px;margin:32px auto;padding:0 16px}
    figure{display:inline-block;margin:10px 0;width:min(455px,100%)}svg{max-width:100%}
    figcaption{font-weight:bold}text{font:12px system-ui;fill:#173348}circle{fill:#08786e}
    h2{border-top:1px solid #ccc;padding-top:18px}</style><h1>CorrNet QCFS</h1>"""
    if smoke:
        html += "<strong>Smoke check only. These scores do not measure full dev performance.</strong>"
    best = min(history[1:], key=lambda row: row["dev_wer"])
    html += f'<p>{dev_clips} development clips ? {metric}</p>'
    html += (f'<h2>ResNet18 and TemporalConv QCFS</h2><p>Before training {history[0]["dev_wer"]:.2f}% ? '
             f'Best trained WER {best["dev_wer"]:.2f}% at epoch {best["epoch"]}</p>')
    html += chart(history, "dev_wer", "Development WER (%)")
    html += chart(history, "loss", "Mean training loss")
    (root / "report.html").write_text(html, encoding="utf-8")
