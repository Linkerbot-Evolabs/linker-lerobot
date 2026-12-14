#!/usr/bin/env python3
"""Rebuild original explanatory figures; no network, datasets or model weights required."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images" / "recap"
OUT.mkdir(parents=True, exist_ok=True)
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if not FONT.is_file():
    raise SystemExit(f"Missing CJK font: {FONT}")
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=str(FONT)).get_name(),
        "font.size": 15,
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "linker-recap-wiki",
        "figure.facecolor": "#F7F9FC",
        "savefig.facecolor": "#F7F9FC",
    }
)

INK = "#182B49"
MUTED = "#52647C"
BLUE = "#2E66BA"
TEAL = "#087F8C"
PURPLE = "#7B57B6"
ORANGE = "#C46D20"
RED = "#BD4C57"
PALE_BLUE = "#E8F0FD"
PALE_TEAL = "#E1F3F1"
PALE_PURPLE = "#EFE9F9"
PALE_ORANGE = "#FFF0DF"
PALE_RED = "#FBE9EC"


def canvas(title, subtitle, height=9):
    fig, ax = plt.subplots(figsize=(16, height))
    ax.set_position([0.035, 0.055, 0.93, 0.84])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    fig.text(0.045, 0.95, title, fontsize=24, color=INK, weight="bold", va="center")
    fig.text(0.045, 0.905, subtitle, fontsize=14, color=MUTED, va="center")
    return fig, ax


def box(ax, x, y, w, h, title, body="", fill=PALE_BLUE, edge=BLUE, fs=17, bs=14):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.4,
    )
    ax.add_patch(patch)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.70,
            title,
            ha="center",
            va="center",
            color=INK,
            fontsize=fs,
            weight="bold",
            linespacing=1.3,
        )
        ax.text(
            x + w / 2,
            y + h * 0.29,
            body,
            ha="center",
            va="center",
            color=MUTED,
            fontsize=bs,
            linespacing=1.45,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            color=INK,
            fontsize=fs,
            weight="bold",
            linespacing=1.4,
        )
    return patch


def arrow(ax, start, end, color=MUTED, curved=0, dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=17,
            lw=1.8,
            color=color,
            linestyle="--" if dashed else "-",
            connectionstyle=f"arc3,rad={curved}",
            shrinkA=2,
            shrinkB=2,
        )
    )


def label(ax, x, y, text, color=MUTED, fs=14, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", color=color, fontsize=fs, linespacing=1.45)


def band(ax, x, y, w, h, text, color, fill):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.5,rounding_size=1.7",
            linewidth=0,
            facecolor=fill,
            alpha=0.65,
            zorder=-5,
        )
    )
    label(ax, x + 1.5, y + h - 3, text, color, 15, ha="left")


def finish(fig, name, source=None):
    if source:
        fig.text(0.045, 0.018, source, fontsize=14, color=MUTED)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=140, metadata={"Date": None} if suffix == "svg" else None)
        if suffix == "svg":
            path = OUT / f"{name}.svg"
            # Keep generated paths compatible with the repository whitespace checks.
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                encoding="utf-8",
            )
    plt.close(fig)


def recap_loop():
    fig, ax = canvas("RECAP：收集经验、评估表现、再训练机器人", "先评估任务记录，再学习动作，多轮重复")
    band(ax, 1, 45, 98, 49, "训练阶段：预测后续表现 → 生成好坏标签 → 带标签学习动作", BLUE, PALE_BLUE)
    band(ax, 1, 7, 98, 31, "执行阶段：动作模型控制机器人，通常不必每步再运行价值网络", TEAL, PALE_TEAL)
    box(ax, 4, 60, 18, 20, "完整任务记录", "示教 / 自主 / 人工纠正\n记录成功或失败")
    box(ax, 29, 60, 18, 20, "价值学习", "看当前观测\n预测后续总得分 V", PALE_PURPLE, PURPLE)
    box(ax, 54, 60, 18, 20, "优势标注", "比较未来 n 步表现\n生成较好 / 较差标签", PALE_PURPLE, PURPLE, bs=14)
    box(ax, 79, 60, 17, 20, "带标签学习动作", "标签作为额外提示\n模仿记录下来的动作", PALE_TEAL, TEAL)
    for a, b in [(22, 29), (47, 54), (72, 79)]:
        arrow(ax, (a + 0.5, 70), (b - 0.5, 70))
    box(ax, 79, 13, 17, 16, "用正标签执行", "一次预测一段动作", PALE_TEAL, TEAL)
    box(ax, 36, 13, 29, 16, "机器人执行 + 必要时人工纠正", "记录新的成功 / 失败过程", PALE_TEAL, TEAL, fs=15)
    box(ax, 4, 13, 18, 16, "合并数据", "进入下一轮", PALE_TEAL, TEAL)
    arrow(ax, (87.5, 59), (87.5, 30), TEAL)
    label(ax, 75, 44, "训练后的动作模型", TEAL)
    arrow(ax, (78.5, 21), (66, 21), TEAL)
    arrow(ax, (35.5, 21), (22.5, 21), TEAL)
    ax.plot([3.5, 0, 0], [21, 21, 70], color=TEAL, lw=1.8)
    arrow(ax, (0, 70), (3.5, 70), TEAL)
    label(ax, 31, 46, "保留从开始到结束的记录及结果")
    finish(fig, "01_recap_loop")


def value_model():
    fig, ax = canvas(
        "RECAP 价值网络",
        "它预测后续总得分 V；默认分别提取图像和文字信息，再拼接到一起",
        height=10,
    )
    band(ax, 1, 32, 98, 59, "默认模式：同时使用图像和文字（vision_language）", BLUE, PALE_BLUE)
    box(ax, 3, 63, 17, 17, "多路相机图像", "每路分别提取信息")
    box(ax, 27, 63, 19, 17, "SigLIP so400m", "384 × 384 图像\n汇总每路图像特征")
    box(ax, 54, 63, 19, 17, "变换为 512 个数", "线性层 + 激活函数")
    box(ax, 80, 63, 17, 17, "有效相机取平均", "得到一组图像特征", fs=15)
    for a, b in [(20, 27), (46, 54), (73, 80)]:
        arrow(ax, (a + 0.5, 71.5), (b - 0.5, 71.5), BLUE)
    box(ax, 3, 35, 17, 17, "任务 + 状态数字", "一起写成文字输入", PALE_PURPLE, PURPLE, fs=16)
    box(ax, 27, 35, 19, 17, "Gemma 3 · 270M", "提取文字特征", PALE_PURPLE, PURPLE, fs=16)
    box(ax, 54, 35, 19, 17, "有效文字取平均", "忽略补齐长度的位置", PALE_PURPLE, PURPLE, fs=15)
    box(ax, 80, 35, 17, 17, "变换为 512 个数", "得到任务 / 状态特征", PALE_PURPLE, PURPLE, fs=16, bs=14)
    for a, b in [(20, 27), (46, 54), (73, 80)]:
        arrow(ax, (a + 0.5, 43.5), (b - 0.5, 43.5), PURPLE)
    # Each branch contributes its vector to concatenation. Separate routes stay clear of labels.
    arrow(ax, (88.5, 62), (99, 56), BLUE)
    ax.plot([99, 99, 88], [56, 23, 23], color=BLUE, lw=1.6)
    arrow(ax, (88, 23), (78, 23), BLUE)
    arrow(ax, (88.5, 34), (78, 23), PURPLE)
    box(ax, 57, 12, 20, 17, "拼接 → 归一化", "1024 个数 → 小型网络", PALE_ORANGE, ORANGE, fs=15)
    box(ax, 29, 12, 20, 17, "201 个回报刻度", "预测各刻度的概率", PALE_ORANGE, ORANGE, fs=16)
    box(ax, 3, 12, 18, 17, "价值 V", "各刻度按概率求平均", PALE_ORANGE, ORANGE)
    arrow(ax, (56.5, 20.5), (49.5, 20.5), ORANGE)
    arrow(ax, (28.5, 20.5), (21.5, 20.5), ORANGE)
    label(ax, 50, 3, "仅图像模式（vision_only）：不读文字，用图像特征直接预测回报。", fs=14)
    finish(fig, "02_value_model")


def advantage_example():
    fig, ax = canvas(
        "从价值到优势：一个五帧算例",
        "教学例子：当前 5 帧，同任务最长 8 帧，失败系数 1，归一化尺度 16；非实测结果",
        height=10,
    )
    rows = [
        ["帧 t", "0", "1", "2", "3", "4（终止）"],
        ["剩余实际总得分 y", "−0.2500", "−0.1875", "−0.1250", "−0.0625", "0"],
        ["每步奖励 r", "−0.0625", "−0.0625", "−0.0625", "−0.0625", "0"],
        ["预测价值 V", "−0.3750", "−0.1250", "−0.1875", "−0.1875", "0"],
        ["n=2 的优势 A", "+0.0625", "−0.1875", "+0.0625", "+0.1250", "0"],
    ]
    table = ax.table(
        cellText=rows,
        cellLoc="center",
        bbox=[0.015, 0.57, 0.97, 0.35],
        colWidths=[0.23, 0.154, 0.154, 0.154, 0.154, 0.154],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#D2DCEB")
        cell.set_linewidth(1)
        cell.set_text_props(color=INK)
        cell.set_facecolor(PALE_BLUE if r == 0 else "white")
        if r == 4:
            cell.set_facecolor(PALE_TEAL if c in [1, 3, 4] else (PALE_RED if c == 2 else PALE_ORANGE))
    label(
        ax,
        50,
        50,
        r"$A_t = r_t + r_{t+1} + V_{t+2} - V_t$" + "   （末尾只加剩余奖励；超出本次任务时，后续价值计 0）",
        fs=17,
    )
    label(ax, 50, 43, "例如 " + r"$A_0$" + " = −0.0625 − 0.0625 − 0.1875 − (−0.3750) = +0.0625", fs=16)
    plot = fig.add_axes([0.10, 0.17, 0.43, 0.205])
    values = np.array([0.0625, -0.1875, 0.0625, 0.125, 0.0])
    plot.bar(range(5), values, color=[TEAL, RED, TEAL, TEAL, MUTED], width=0.55)
    plot.axhline(0.0625, color=ORANGE, linestyle="--", lw=1.6)
    plot.axhline(0, color="#A8B6C7", lw=0.8)
    plot.set_xticks(range(5), [f"帧 {i}" for i in range(5)])
    plot.set_yticks([-0.1875, 0, 0.0625, 0.125])
    plot.set_ylim(-0.225, 0.175)
    plot.tick_params(labelsize=14)
    plot.set_facecolor("#F7F9FC")
    for spine in ["top", "right"]:
        plot.spines[spine].set_visible(False)
    plot.set_ylabel("优势 A", fontsize=14)
    box(
        ax,
        57,
        16,
        40,
        22,
        "希望选出优势前 40%",
        "按优势排序，分界值为 0.0625\n保留 A ≥ 0.0625：帧 0 / 2 / 3\n并列分数一起保留，实际选中 60%",
        PALE_ORANGE,
        ORANGE,
        fs=17,
        bs=14,
    )
    label(ax, 50, 6, "“正标签”表示达到该任务的分界值；并不总是 A > 0。", fs=15)
    finish(
        fig,
        "03_advantage_example",
        "分组仅用表内 5 帧，未作人工介入覆盖。",
    )


def policy_conditioning():
    fig, ax = canvas(
        "用优势标签学动作：训练时学两类，执行时选正类",
        "以 pi0.5 为例：学习如何把随机噪声逐步变成动作，称为流匹配（flow matching）",
        height=11,
    )
    band(
        ax,
        1,
        53,
        98,
        41,
        "训练：标签告诉模型这段行为相对较好还是较差；原来的动作学习方法不变",
        BLUE,
        PALE_BLUE,
    )
    box(ax, 3, 69, 22, 16, "同一批训练数据", "正标签 / 负标签\n观测、任务、一段动作")
    box(
        ax,
        33,
        69,
        27,
        16,
        "任务文字后加优势标签",
        "positive / negative\n训练时随机省略标签",
        PALE_PURPLE,
        PURPLE,
        fs=16,
        bs=14,
    )
    box(ax, 68, 69, 28, 16, "同一个动作模型", "全部样本参与训练\n预测调整方向与幅度 vθ", PALE_TEAL, TEAL)
    arrow(ax, (25.5, 77), (32.5, 77))
    arrow(ax, (60.5, 77), (67.5, 77))
    label(
        ax,
        50,
        59,
        r"$x_{\tau}=\tau\epsilon+(1-\tau)a$"
        + "    ·    "
        + r"$\mathcal{L}_{FM}=\mathbb{E}\left[\|v_{\theta}-(\epsilon-a)\|^2\right]$",
        fs=22,
    )
    band(ax, 1, 19, 98, 29, "执行：输入原观测和任务，再加 positive（正）标签", TEAL, PALE_TEAL)
    box(ax, 5, 25, 19, 13, "纯噪声 ε", "τ = 1", PALE_TEAL, TEAL)
    box(ax, 38, 25, 24, 13, "逐步调整噪声", "重复模型预测与更新", PALE_TEAL, TEAL, bs=14)
    box(ax, 76, 25, 19, 13, "一段连续动作", "τ = 0", PALE_TEAL, TEAL)
    arrow(ax, (24.5, 31.5), (37.5, 31.5), TEAL)
    arrow(ax, (62.5, 31.5), (75.5, 31.5), TEAL)
    label(ax, 50, 12, "可选的双分支引导（CFG）：a = a无标签 + β (a正标签 − a无标签)", fs=16, color=PURPLE)
    label(ax, 50, 5, "这里混合两次预测的最终动作；“无标签”仍有任务和观测，不是负标签分支。", fs=14)
    finish(fig, "04_policy_conditioning")


def pi06_architecture():
    fig, ax = canvas(
        "官方 π0.6 的基础架构",
        "这是 π*0.6 的动作模型基础：读图、理解任务、生成动作；与价值网络分开",
        height=10,
    )
    box(
        ax,
        3,
        66,
        23,
        22,
        "先输入观测和任务",
        "图像（最多 4 路 448²）\n任务 + 状态数字\n可选的额外说明",
        fs=18,
        bs=14,
    )
    box(ax, 37, 66, 28, 22, "理解图像与文字", "基础模型 Gemma 3 · 4B\n提取图像和文字特征", fs=19, bs=15)
    box(ax, 77, 66, 20, 22, "文字 / 编码输出", "动作编码（FAST）\n下一步子任务等", PALE_PURPLE, PURPLE, fs=17)
    arrow(ax, (26.5, 77), (36.5, 77), BLUE)
    arrow(ax, (65.5, 77), (76.5, 77), PURPLE)
    box(ax, 3, 26, 23, 18, "随机噪声 + 生成进度", "连续动作生成的起点", PALE_TEAL, TEAL)
    box(ax, 37, 26, 28, 18, "动作专家 · 约 860M", "利用观测特征生成动作", PALE_TEAL, TEAL, fs=18, bs=14)
    box(ax, 77, 26, 20, 18, "一段连续动作", "控制机器人运动", PALE_TEAL, TEAL)
    arrow(ax, (26.5, 35), (36.5, 35), TEAL)
    arrow(ax, (65.5, 35), (76.5, 35), TEAL)
    arrow(ax, (44, 65), (44, 45), BLUE)
    label(ax, 32, 55, "读取观测特征", color=BLUE, fs=14)
    arrow(ax, (59, 45), (59, 65), RED, dashed=True)
    ax.plot([56.5, 61.5], [55, 55], lw=3.3, color=RED)
    label(ax, 76, 55, "动作训练信号到此为止", color=RED, fs=14)
    box(
        ax,
        4,
        5,
        92,
        13,
        "两部分分别学习（Knowledge Insulation）",
        "图文模型学习动作编码等任务；动作专家学习连续动作，但该动作损失不更新图文模型。",
        PALE_ORANGE,
        ORANGE,
        fs=17,
        bs=14,
    )
    finish(fig, "05_pi06_architecture")


def human_takeover():
    fig, ax = canvas(
        "模型与人工怎样交接控制权",
        "三状态交接示意：模型控制、人工接管、释放后按当前观测重新预测。",
        height=12,
    )
    band(ax, 1, 52, 98, 43, "控制流：切换按键决定交接，释放时重新观察和预测", BLUE, PALE_BLUE)
    box(ax, 4, 62, 23, 23, "S0 · 模型控制", "运行策略，选用模型动作\n按动作块逐步执行", fs=18, bs=15)
    box(
        ax,
        38,
        62,
        23,
        23,
        "S1 · 人工接管",
        "选用遥操作动作\n此时不运行策略",
        PALE_ORANGE,
        ORANGE,
        fs=18,
        bs=15,
    )
    box(
        ax,
        72,
        62,
        24,
        23,
        "S2 · 释放接管",
        "清空旧动作队列和缓存\n按当前观测重算模型动作",
        PALE_TEAL,
        TEAL,
        fs=18,
        bs=14,
    )
    arrow(ax, (27.5, 74), (37.5, 74))
    label(ax, 32.5, 78.5, "按键接管", fs=13)
    arrow(ax, (61.5, 74), (71.5, 74))
    label(ax, 66.5, 78.5, "再次按键", fs=13)
    ax.plot([84, 84, 15.5], [61.5, 54, 54], color=TEAL, lw=1.8)
    arrow(ax, (15.5, 54), (15.5, 61.5), TEAL)
    label(ax, 49, 56.8, "S2 当帧执行新模型动作；保存该帧后回到 S0", color=TEAL, fs=14)

    band(ax, 1, 13, 98, 33, "数据流：每帧保存观测与选用动作，一轮结束时标记成功 / 失败", PURPLE, PALE_PURPLE)
    box(
        ax,
        4,
        23,
        27,
        15,
        "每帧保存",
        "observations · action\n接管标记 · 状态 · 采集者",
        PALE_PURPLE,
        PURPLE,
        fs=17,
        bs=14,
    )
    box(
        ax,
        39,
        23,
        25,
        15,
        "每轮结果 outcome",
        "success / failure\n与完整过程一起进入训练",
        PALE_PURPLE,
        PURPLE,
        fs=17,
        bs=14,
    )
    box(
        ax,
        72,
        23,
        24,
        15,
        "离线学习",
        "训练价值网络\n计算优势，再训练动作模型",
        PALE_PURPLE,
        PURPLE,
        fs=17,
        bs=14,
    )
    ax.plot([15.5, 0, 0], [51, 51, 30.5], color=PURPLE, lw=1.8, linestyle="--")
    arrow(ax, (0, 30.5), (3.5, 30.5), PURPLE, dashed=True)
    arrow(ax, (31.5, 30.5), (38.5, 30.5), PURPLE)
    arrow(ax, (64.5, 30.5), (71.5, 30.5), PURPLE)
    label(ax, 50, 17, "人工接管帧可被规则赋予正标签；这不是价值网络对该帧的预测。", color=PURPLE, fs=14)
    label(ax, 50, 7, "S1 的 policy_action 保存为全 0 占位；它不是当时模型会输出的动作。", color=RED, fs=15)
    label(ax, 50, 2, "action 记录选用的动作命令；后续机器人处理仍可能限幅，不能把它等同于实际运动。", fs=13)
    finish(fig, "06_human_takeover")


def linker_actor():
    fig, ax = canvas(
        "π0.5 动作策略与 RECAP 条件",
        "PI05 动作模型；下面展示默认 native_alignment=True 的训练范围。",
        height=12,
    )
    band(ax, 1, 57, 98, 37, "观测前缀：先理解环境与任务，再让动作专家读取这些特征", BLUE, PALE_BLUE)
    box(
        ax,
        4,
        62,
        25,
        22,
        "图像 + 任务 + 状态",
        "状态先归一化，再离散化\n任务中加入优势标签\npositive / negative / 无标签",
        fs=18,
        bs=14,
    )
    box(ax, 40, 62, 25, 22, "PI05 图文模型（VLM）", "编码图像和任务文字\n默认冻结，不更新权重", fs=17, bs=15)
    box(ax, 76, 62, 20, 22, "前缀特征", "供动作专家读取\n推理时可缓存", fs=18, bs=15)
    arrow(ax, (29.5, 73), (39.5, 73), BLUE)
    arrow(ax, (65.5, 73), (75.5, 73), BLUE)

    band(ax, 1, 19, 98, 32, "动作生成：预测流的方向，沿反向时间从噪声逐步生成动作", TEAL, PALE_TEAL)
    box(
        ax,
        4,
        27,
        25,
        15,
        "带噪动作 + 时间 τ",
        "训练：给真实动作加噪\n推理：从随机噪声开始",
        PALE_TEAL,
        TEAL,
        fs=18,
        bs=14,
    )
    box(
        ax,
        40,
        27,
        25,
        15,
        "动作专家 + 投影层",
        "读取前缀和带噪动作\n时间 MLP 提供条件",
        PALE_TEAL,
        TEAL,
        fs=18,
        bs=14,
    )
    box(ax, 76, 27, 20, 15, "预测流方向 vθ", "迭代更新 → 动作块", PALE_TEAL, TEAL, fs=18, bs=14)
    arrow(ax, (29.5, 34.5), (39.5, 34.5), TEAL)
    arrow(ax, (65.5, 34.5), (75.5, 34.5), TEAL)
    ax.plot([86, 86, 52.5], [61.5, 54, 54], color=BLUE, lw=1.8)
    arrow(ax, (52.5, 54), (52.5, 42.5), BLUE)
    label(ax, 73, 56, "读取前缀特征", color=BLUE, fs=14)
    label(ax, 50, 22, "流匹配损失只更新：完整动作专家、动作输入 / 输出投影层、时间 MLP。", color=TEAL, fs=14)

    box(
        ax,
        3,
        2,
        44,
        12,
        "FP32 主参数参与优化",
        "保持已有数值对齐路径；计算中仍有指定的混合精度。",
        PALE_ORANGE,
        ORANGE,
        fs=17,
        bs=13,
    )
    box(
        ax,
        53,
        2,
        44,
        12,
        "价值网络在 actor 训练之前使用",
        "离线生成优势标签；actor 损失不向价值网络反传。",
        PALE_PURPLE,
        PURPLE,
        fs=17,
        bs=13,
    )
    finish(fig, "07_linker_actor")


if __name__ == "__main__":
    builders = (
        recap_loop,
        value_model,
        advantage_example,
        policy_conditioning,
        pi06_architecture,
        human_takeover,
        linker_actor,
    )
    for build in builders:
        build()
    print(f"Generated {len(builders)} figures as PNG + SVG under {OUT}")
