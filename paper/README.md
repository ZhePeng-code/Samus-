# SAMUS 课程论文

本目录包含基于当前 SAMUS 项目事实撰写的中文 IEEE 双栏会议论文源文件。

## 文件

- `paper.tex`：IEEEtran `conference` 模式论文源文件；中文排版使用 XeLaTeX、`fontspec` 和 `xeCJK`。
- `references.bib`：正文引用对应的 BibTeX 文献。
- `figures/loss_curve_US30K.png`：项目原始训练曲线。
- `figures/camus_case_worst.png`、`figures/camus_case_high.png`：来自项目 CAMUS 测试结果目录的真实可视化，未伪造或替换预测。

## 编译

需要从 [IEEE 官方会议论文模板页](https://www.ieee.org/conferences/publishing/templates) 获取 `IEEEtran.cls`，并安装完整 XeLaTeX 发行版、`xeCJK`、`fontspec`、TikZ，以及 Noto CJK SC 和 TeX Gyre Termes 字体。编译顺序：

```sh
xelatex paper.tex
bibtex paper
xelatex paper.tex
xelatex paper.tex
```

当前执行环境没有 `xelatex`、`pdflatex`、`bibtex` 或 `IEEEtran.cls`，因此本次无法生成并验证 `paper.pdf`。源文件使用 IEEE 官方会议类声明 `\documentclass[conference]{IEEEtran}`，可在安装模板和中文支持包后编译。

## 尚待完善

- 将作者姓名替换为课程作业提交者的真实信息。
- 训练环境按当前服务器可见的 `samus` conda 环境记录；仓库 `requirements.txt` 中声明的 PyTorch 1.8.0+cu111 与当前环境 PyTorch 2.5.1+cu124 不一致。若历史训练使用了不同环境，请据实际运行记录修订。
- 纸面测试指标由 `result/CAMUS/SAMUS/badcases.csv` 按当前评价实现重新聚合；测试配置和用户确认的权重路径为 `checkpoints/US30K/SAMUS.pth`，但项目未记录 checkpoint 哈希或完整测试命令，不能证明该文件与 epoch 39 的最佳验证快照完全相同。
- 当前 CAMUS 指标仅适用于 200 条类别 1 样本及 Ground Truth 质心单点提示条件；没有 HD95、完整测试集评估、对照基线或消融实验。

## 事实边界

论文将原始 SAMUS 论文结果与本项目结果分开描述。当前结果不与原论文结果作直接数值比较；代码生成的框提示没有进入 `Samus.forward`，评价指标中的 Hausdorff 距离为 Manhattan HD（像素），不是 HD95。
