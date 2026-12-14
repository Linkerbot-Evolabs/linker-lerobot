#!/usr/bin/env python3
"""Render local equation assets in the single RECAP Markdown document.

Run from any directory. Requires matplotlib; no model or
network access is used. Equation markers in Markdown retain editable sources.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs/technical/recap.md"
EQUATIONS = ROOT / "docs/images/recap/equations"
EQUATIONS_LINK = Path(os.path.relpath(EQUATIONS, DOCUMENT.parent)).as_posix()
# Separate rows keep each equation readable without an external TeX engine.
FORMULAS = {
    "bins": (
        "价值档位",
        (r"z_i=-1+\frac{i}{200},\qquad i=0,1,\ldots,200",),
    ),
    "value": (
        "价值分布的期望",
        (r"p_i=\operatorname{softmax}(\ell)_i,\qquad V_\phi(s)=\sum_{i=0}^{200}p_i z_i",),
    ),
    "return": ("不折扣的回报", (r"G_t=\sum_{j=t}^{L-1}r_j",)),
    "legacy": (
        "默认回报与归一化",
        (
            r"C_k=c_{\mathrm{fail}}M_k,\qquad G_t=-(L-1-t)-F C_k",
            r"y_t=\operatorname{clip}\left(\frac{G_t}{M_k+C_k},-1,0\right)",
        ),
    ),
    "takeover": (
        "进入人工前的自主帧奖励",
        (r"r_t=-1-\lambda\,\mathbf{1}[h_t=0,\ h_{t+1}=1],\qquad 0\leq t\leq L-3",),
    ),
    "twohot": (
        "相邻两档的监督权重",
        (
            r"q_l=\frac{z_u-y}{z_u-z_l},\qquad q_u=\frac{y-z_l}{z_u-z_l},\qquad q_l+q_u=1",
            r"q_i=0\ (i\notin\{l,u\}),\qquad q_l z_l+q_u z_u=y",
        ),
    ),
    "value_loss": (
        "价值分布交叉熵",
        (r"\mathcal{L}_V=-\frac{1}{B}\sum_{b=1}^{B}w_b\sum_{i=0}^{200}q_{bi}\log p_{bi}",),
    ),
    "advantage": (
        "n 步优势",
        (r"A_t=\sum_{j=0}^{m-1}\widetilde{r}_{t+j}+\overline{V}_{t+n}-V_t,\qquad m=\min(n,L-t)",),
    ),
    "threshold": (
        "每任务分位数与二值标签",
        (
            r"\eta_k=\operatorname{Quantile}_{1-\rho}\left(\{A_t:\operatorname{task}(t)=k\}\right)",
            r"I_t=\mathbf{1}[A_t\geq\eta_k]",
        ),
    ),
    "flow": (
        "带噪动作与监督方向",
        (r"x_\tau=(1-\tau)a+\tau\epsilon,\qquad u_\tau=\epsilon-a",),
    ),
    "flow_time": (
        "训练流时间的采样",
        (r"z\sim\operatorname{Beta}(1.5,1.0),\qquad \tau=0.999z+0.001",),
    ),
    "actor_loss": (
        "动作策略损失",
        (
            r"\mathcal{L}_{\mathrm{actor}}=\frac{1}{BHD_{\mathrm{pad}}}"
            r"\sum_{b=1}^{B}\sum_{h=1}^{H}\sum_{d=1}^{D_{\mathrm{pad}}}"
            r"\left[v_\theta(x_\tau,\tau,c)_{bhd}-(\epsilon-a)_{bhd}\right]^2",
        ),
    ),
    "time_condition": (
        "流时间条件",
        (
            r"c_\tau=\operatorname{SiLU}\left("
            r"W_2\operatorname{SiLU}(W_1\operatorname{TimeEmbed}(\tau)+b_1)+b_2\right)",
        ),
    ),
    "adarms": (
        "时间条件控制的归一化",
        (
            r"(s,b,g)=W_{\mathrm{mod}}c_\tau+b_{\mathrm{mod}}",
            r"\operatorname{AdaRMS}(h,c_\tau)="
            r"\frac{h}{\sqrt{\operatorname{mean}(h^2)+\varepsilon_{\mathrm{norm}}}}\odot(1+s)+b",
        ),
    ),
    "residual": (
        "带门控的残差更新",
        (r"h_{\mathrm{next}}=h+g\odot F\left(\operatorname{AdaRMS}(h,c_\tau)\right)",),
    ),
    "sampling": (
        "从噪声到动作的 Euler 更新",
        (
            r"x_1=\epsilon,\qquad x_{\tau-\Delta}=x_\tau-\Delta v_\theta(x_\tau,\tau,c),"
            r"\qquad \Delta=\frac{1}{N}",
        ),
    ),
    "rtc_loss": (
        "RTC 后缀损失",
        (
            r"\mathcal{L}_{\mathrm{RTC}}="
            r"\frac{\sum_{b,h,d}m_{bh}\left[v_\theta(x_\tau,\tau,c)_{bhd}-(\epsilon-a)_{bhd}\right]^2}"
            r"{D_{\mathrm{pad}}\sum_{b,h}m_{bh}}",
        ),
    ),
    "cfg": (
        "上游录制包装的动作混合",
        (r"a=a_{\mathrm{base}}+\beta\left(a_{\mathrm{positive}}-a_{\mathrm{base}}\right)",),
    ),
}

MARKER = re.compile(r"<!-- equation:([a-z_]+) -->.*?<!-- /equation -->", re.DOTALL)


def render_equations(keys: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {"svg.fonttype": "path", "svg.hashsalt": "linker-recap-wiki-v1", "mathtext.fontset": "stix"}
    )
    EQUATIONS.mkdir(parents=True, exist_ok=True)
    for key in keys:
        _, rows = FORMULAS[key]
        fig = plt.figure(figsize=(12, max(1.1, len(rows) * 0.85)), dpi=160)
        for number, row in enumerate(rows):
            fig.text(
                0.02,
                1 - (number + 0.5) / len(rows),
                f"${row}$",
                fontsize=20,
                color="#172b4d",
                va="center",
            )
        for extension in ("svg", "png"):
            metadata = {"Date": None} if extension == "svg" else {"Software": "Linker RECAP Wiki"}
            fig.savefig(
                EQUATIONS / f"{key}.{extension}",
                bbox_inches="tight",
                pad_inches=0.15,
                facecolor="white",
                metadata=metadata,
            )
            if extension == "svg":
                path = EQUATIONS / f"{key}.svg"
                # Matplotlib puts trailing spaces in multiline path attributes.
                path.write_text(
                    "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                    encoding="utf-8",
                )
        plt.close(fig)


def equation_block(match: re.Match[str]) -> str:
    key = match.group(1)
    title, rows = FORMULAS[key]
    latex = "\n".join(rows)
    if len(rows) > 1:
        latex = "\\begin{gathered}\n" + " \\\\\n".join(rows) + "\n\\end{gathered}"
    return (
        f"<!-- equation:{key} -->\n\n"
        f'<div class="equation">\n\n'
        f"![公式：{title}]({EQUATIONS_LINK}/{key}.svg)\n\n"
        f"</div>\n\n"
        f"<details>\n<summary>查看可复制的 LaTeX：{title}</summary>\n\n"
        f"```latex\n{latex}\n```\n\n</details>\n\n<!-- /equation -->"
    )


def main() -> None:
    text = DOCUMENT.read_text(encoding="utf-8")
    found = [match.group(1) for match in MARKER.finditer(text)]
    if not found or not set(found).issubset(FORMULAS) or len(found) != len(set(found)):
        raise ValueError("Equation markers must reference known equations without duplicates.")
    with tempfile.TemporaryDirectory(prefix="recap-wiki-mpl-") as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            render_equations(found)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous
    updated = MARKER.sub(equation_block, text)
    if updated != text:
        DOCUMENT.write_text(updated, encoding="utf-8")
    print(f"Updated {len(found)} equations: {DOCUMENT}")


if __name__ == "__main__":
    main()
