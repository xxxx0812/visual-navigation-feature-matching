"""Build a six-page Chinese report from verified experimental records.

Optional build dependencies: pip install reportlab==4.2.5 pymupdf==1.24.14
The study itself requires only requirements.txt.
"""
from pathlib import Path
import csv
import json
import math

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, Image, PageBreak, KeepTogether)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FIGS = RESULTS / 'figures'
OUTPUT = ROOT.parent


def main():
    summary = json.loads((RESULTS / 'summary.json').read_text('utf-8'))
    config = json.loads((RESULTS / 'config.json').read_text('utf-8'))
    hardware = json.loads((ROOT / 'hardware.json').read_text('utf-8'))
    run = json.loads((RESULTS / 'run_summary.json').read_text('utf-8'))
    manifest = json.loads((ROOT / 'asset_manifest.json').read_text('utf-8'))
    with (RESULTS / 'raw_results.csv').open(encoding='utf-8', newline='') as f:
        raw = list(csv.DictReader(f))
    pdfmetrics.registerFont(TTFont('Chinese', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
    styles = {
        'title': ParagraphStyle('title', fontName='Chinese', fontSize=16.5, leading=24,
                                textColor=colors.black, alignment=TA_CENTER, spaceAfter=10, wordWrap='CJK'),
        'h': ParagraphStyle('h', fontName='Chinese', fontSize=12, leading=19,
                            textColor=colors.black, spaceBefore=9, spaceAfter=6, keepWithNext=True, wordWrap='CJK'),
        'body': ParagraphStyle('body', fontName='Chinese', fontSize=9.5, leading=15,
                               textColor=colors.black, spaceAfter=7, wordWrap='CJK'),
        'small': ParagraphStyle('small', fontName='Chinese', fontSize=8.2, leading=12,
                                textColor=colors.HexColor('#333333'), spaceAfter=6, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='Chinese', fontSize=8.3, leading=12,
                               textColor=colors.black, wordWrap='CJK'),
        'caption': ParagraphStyle('caption', fontName='Chinese', fontSize=8.2, leading=12,
                                  alignment=TA_CENTER, spaceAfter=8, wordWrap='CJK'),
    }
    story, markdown = [], []

    def text(value, style='body'):
        value = value.replace('\u2013', '-').replace('\u2014', '-')
        story.append(Paragraph(value, styles[style]))
        prefix = '# ' if style == 'title' else '## ' if style == 'h' else ''
        markdown.append(prefix + value.replace('<b>', '**').replace('</b>', '**').replace('<br/>', '\n') + '\n')

    def table(headers, data, widths=None):
        data = [[str(cell).replace('\u2013', '-').replace('\u2014', '-') for cell in row] for row in data]
        wrapped = [[Paragraph(str(cell), styles['cell']) for cell in row] for row in [headers] + data]
        t = Table(wrapped, colWidths=widths, hAlign='CENTER', repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e5edf3')),
            ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#d9d9d9')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.extend([t, Spacer(1, 8)])
        markdown.append('| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join(['---'] * len(headers)) + ' |')
        markdown.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in data)
        markdown.append('')

    def figure(path, caption, width=503, max_height=None):
        image = Image(str(path))
        scale = width / image.imageWidth
        if max_height is not None:
            scale = min(scale, max_height / image.imageHeight)
        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale
        image.hAlign = 'CENTER'
        story.extend([image, Spacer(1, 3), Paragraph(caption, styles['caption'])])
        markdown.append(f'![{caption}](visual_navigation_project/{path.relative_to(ROOT).as_posix()})\n')

    def page():
        story.append(PageBreak()); markdown.append('\n---\n')

    orb, sp = summary['overall']['ORB'], summary['overall']['SuperPoint']
    def num(x): return f'{x:.1f}'
    def delta(x): return f'{x:+.1f}'
    def condition(name, level, method):
        return next(r for r in summary['conditions'] if r['condition'] == name and r['level'] == level and r['method'] == method)
    def sample(scene, target, kind, level, method):
        return next(r for r in raw if r['scene'] == scene and int(float(r['target'])) == target
                    and r['condition'] == kind and float(r['level']) == level
                    and r['method'] == method and int(float(r['budget'])) == 1024)

    text('光照变化与模糊条件下视觉导航前端特征匹配评估', 'title')
    text('姓名：待填写　　学号：待填写　　专业：电子信息<br/>复现代码：随附 visual_navigation_project；GitHub 链接待补充（可选）', 'small')
    text('摘要', 'h')
    text(f'为分析视觉导航前端在成像条件变化下的可靠性，本文比较 ORB 与预训练 SuperPoint 的局部特征匹配流程。'
         f'使用 Oxford VGG Affine 数据集的 8 个场景、40 个基础图像对，在统一预处理和双向最近邻规则下，'
         f'构造原始、Gamma 亮度变换和附加高斯模糊共 360 个图像对条件。以数据集真实单应矩阵衡量匹配正确性，'
         f'并统计几何估计成功率、正确匹配数和 CPU 耗时。全部条件下，ORB 与 SuperPoint 的宏平均匹配正确率分别为 '
         f'{num(orb["precision_pct"])}% 和 {num(sp["precision_pct"])}%，几何估计成功率分别为 '
         f'{num(orb["success3_pct"])}% 和 {num(sp["success3_pct"])}%。结果提示应综合考虑匹配质量、几何可靠性与运行代价，'
         f'不能仅凭网络类型或匹配数量判断导航前端的优劣。')
    text('1 研究问题与价值', 'h')
    text('视觉定位和 SLAM 通常需要从不同图像中寻找可靠对应。光照变化会改变局部灰度分布，模糊会削弱角点与纹理，'
         '从而影响后续几何估计。对于计算资源有限的导航设备，可靠性与计算代价同样重要。本文将问题限定为：'
         '在受控亮度和模糊变化下，学习式局部特征是否比传统特征更可靠；关键点数量如何影响正确对应与几何估计；'
         '性能差异是否值得额外的 CPU 运行开销。本文不训练新网络，也不声称实现完整导航系统。')
    text('2 数据与运行环境', 'h')
    text('采用 Oxford VGG Affine 公共评测数据[3]，每个场景含 6 幅图像，将第 1 幅与其余 5 幅配对。'
         '数据提供从参考图到目标图的单应矩阵。原始变化包括模糊、视角、尺度旋转、光照和压缩，因此原始条件本身也包含困难样本。')
    table(['场景', '主要原始变化', '基础图像对'], [
        ['bikes、trees', '模糊', '10'], ['graf、wall', '视角', '10'],
        ['bark、boat', '尺度与旋转', '10'], ['leuven', '光照', '5'], ['ubc', 'JPEG 压缩', '5']], [150, 230, 123])
    text(f'实验在 {hardware["os"]}、{hardware["cpu"]}、约 16 GB 内存的个人电脑运行。'
         f'电脑另有 RTX 2050 4 GB 显卡，但本实验统一使用 CPU，OpenCV 单线程、PyTorch 4 线程。'
         f'环境为 Python {config["python"]}、PyTorch {config["torch"]}、OpenCV {config["opencv"]}、NumPy {config["numpy"]}。', 'small')
    page()

    text('3 方法选择与实现', 'h')
    text('<b>传统基线。</b> ORB[1] 使用人工设计的关键点与二进制描述子，其优势是计算开销较小。'
         '本实验采用 OpenCV 的 ORB 实现，以 Hamming 距离衡量描述子相似度。')
    text('<b>深度方法。</b> SuperPoint[2] 通过共享卷积编码器和关键点、描述子两个输出分支，联合生成位置置信度与局部描述子。'
         '使用原作者公开预训练权重，只进行推理，检测置信度阈值为 0.015，非极大值抑制距离为 4。'
         '对归一化浮点描述子使用 L2 距离。')
    text('<b>共同匹配流程。</b> 两种方法均保留相互最近邻的对应，不添加描述子距离阈值。'
         '该规则减少匹配器差异和测试集调参，但不保证是每种方法的最佳配置。'
         '图像最长边不超过 640 像素，宽高向下对齐到 8 的倍数；按各自响应最多保留 1024 个关键点。'
         '预算是上限，并不强制两种方法检测到相同数量的点。')
    text('流程：图像预处理 → ORB 或 SuperPoint → 双向最近邻匹配 → RANSAC 几何估计 → 真实几何评测。', 'small')
    text('4 实验设计与评价指标', 'h')
    text('<b>受控干扰。</b> 参考图保持不变，仅改变目标图。Gamma 变换采用 I_out = I_in^gamma，'
         '输入归一化到 0–1，gamma 取 0.5、0.75、1.5、2.0；其中大于 1 使图像变暗。'
         '高斯模糊标准差 sigma 取 1、2、3、4 像素，作用于缩放后的目标图，不与 Gamma 叠加。'
         '加上原始条件，共 40 × 9 = 360 个条件，每种方法分别评测。')
    text('<b>真实几何与坐标。</b> 若两图缩放矩阵分别为 S_ref 与 S_target，使用 '
         'H_resized = S_target H_original inverse(S_ref)。将参考点通过真实 H 投影到目标图，'
         '投影误差小于 3 像素的匹配计为正确。正确率为正确匹配数除以全部输出匹配数，无匹配时记 0。'
         '同时报告正确匹配数，避免少量正确对应造成正确率虚高。')
    text('<b>几何估计。</b> 对全部输出匹配运行 RANSAC[4]，重投影阈值 3 像素，最多 5000 次迭代，置信度 0.999。'
         '分别用估计 H 和真实 H 映射参考图四个角点，平均距离小于 3 像素记成功；另保存 5 和 10 像素阈值结果。'
         '不足 4 个对应、估计失败或数值无效均记失败，不删除样本。匹配真值不使用 RANSAC 自己选出的内点。')
    text('<b>计时与汇总。</b> 模型预热后，每个操作重复 3 次取中位数。单对耗时为两图特征提取、匹配和 RANSAC 时间之和，'
         '不含加载、读盘、干扰生成和绘图。参考特征跨目标复用，但报告的独立图像对耗时仍加回参考提取时间。'
         '正确率和成功率按图像对条件等权宏平均。数据不用于训练或调参，参数在运行前固定。')
    text('<b>消融与完整性。</b> 在原始、gamma=2、sigma=2 条件下比较 256、512、1024 档关键点，'
         '共 120 个条件。较小预算从同一 1024 候选点集合截取得到，不代表网络前向加速。'
         '主实验 720 条记录与新增消融 480 条合计 1200 条，每条保存匹配数、正确数、角点误差和计时。')
    page()

    text('5 主实验结果', 'h')
    text('表 1 分别汇总原始条件、四档亮度变化及四档附加模糊。每个方法在三组中分别评测 40、160、160 个条件。'
         '正确率为宏平均，正确数为每对图像均值，成功率采用平均角点误差小于 3 像素的标准。')
    names = {'clean': '原始', 'gamma': '亮度变化', 'blur': '附加模糊'}
    table(['条件', '方法', '正确率 %', '正确数', '成功率 %', 'CPU 耗时 ms'], [
        [names[r['group']], r['method'], num(r['precision_pct']), num(r['correct_mean']), num(r['success3_pct']), num(r['pair_ms_mean'])]
        for r in summary['groups']], [61, 82, 83, 72, 85, 120])
    text('表 1 不同干扰类型下的对比结果', 'caption')
    figure(FIGS / 'robustness_curves.png', '图 1 亮度与模糊强度变化下的匹配正确率 正确匹配数和几何估计成功率', max_height=266)
    text(f'全部 360 个条件中，SuperPoint 相对 ORB 的正确率差为 '
         f'{delta(sp["precision_pct"]-orb["precision_pct"])} 个百分点，几何成功率差为 '
         f'{delta(sp["success3_pct"]-orb["success3_pct"])} 个百分点。'
         f'平均每对图像的正确匹配数分别为 ORB {num(orb["correct_mean"])}、SuperPoint {num(sp["correct_mean"])}。'
         '三项指标体现不同侧面，不能仅凭输出对应数量认定几何估计一定可靠。')
    clean_o = condition('clean', 0, 'ORB')
    clean_s = condition('clean', 0, 'SuperPoint')
    blur_o = next(r for r in summary['groups'] if r['group'] == 'blur' and r['method'] == 'ORB')
    blur_s = next(r for r in summary['groups'] if r['group'] == 'blur' and r['method'] == 'SuperPoint')
    text(f'原始条件下，ORB 的几何成功率为 {num(clean_o["success3_pct"])}%，高于 SuperPoint 的 '
         f'{num(clean_s["success3_pct"])}%；附加模糊组中则分别为 {num(blur_o["success3_pct"])}% 和 '
         f'{num(blur_s["success3_pct"])}%，SuperPoint 高 {num(blur_s["success3_pct"]-blur_o["success3_pct"])} 个百分点。'
         '因此平均优势随干扰类型而变，并非深度方法在所有条件下均占优。')
    text(f'ORB 与 SuperPoint 的 CPU 平均单对耗时分别为 {num(orb["pair_ms_mean"])} ms 和 '
         f'{num(sp["pair_ms_mean"])} ms，后者为前者的约 {sp["pair_ms_mean"]/orb["pair_ms_mean"]:.1f} 倍。'
         '该差异仅描述本机 CPU 和当前实现，不等同于显卡推理速度，也不能据此给出完整导航帧率。')
    page()

    text('6 关键点数量消融与场景差异', 'h')
    text('三档预算在同一组 120 个图像对条件上评测。两种方法均按自身检测响应排序截取子集，因此该实验检验关键点数量取舍，'
         '不消除检测器和描述子差异，也不代表低预算网络经过了剪枝。')
    table(['预算', '方法', '正确率 %', '正确数', '成功率 %'], [
        [str(r['budget']), r['method'], num(r['precision_pct']), num(r['correct_mean']), num(r['success3_pct'])]
        for r in summary['ablation']], [65, 110, 110, 110, 108])
    text('表 2 三档关键点预算下的消融结果', 'caption')
    figure(FIGS / 'keypoint_ablation.png', '图 2 关键点预算与匹配及几何估计的关系', max_height=137)
    a512 = next(r for r in summary['ablation'] if r['budget'] == 512 and r['method'] == 'SuperPoint')
    a1024 = next(r for r in summary['ablation'] if r['budget'] == 1024 and r['method'] == 'SuperPoint')
    text(f'SuperPoint 从 512 增至 1024 点时，正确率约为 {num(a512["precision_pct"])}% 与 '
         f'{num(a1024["precision_pct"])}%，但正确匹配数由 {num(a512["correct_mean"])} 增至 '
         f'{num(a1024["correct_mean"])}，成功率由 {num(a512["success3_pct"])}% 增至 {num(a1024["success3_pct"])}%。'
         '这说明正确率平台不等于有效对应数或几何成功率的平台。'
         '本实验保留完整的网络前向计算，因此只能据此讨论匹配子集的效果，不能将关键点数量降低直接解释为深度网络推理提速。')
    text('同一场景的多对图像和干扰结果具有相关性。为避免把 360 个条件当成 360 个独立场景，以 8 个场景为抽样单位进行 '
         '10000 次成组 bootstrap，观察 SuperPoint 减 ORB 的差异范围。')
    bootstrap = summary['paired_scene_bootstrap']
    labels = {'precision_pct': '正确率差 百分点', 'success3_pct': '成功率差 百分点', 'correct_mean': '正确匹配数差'}
    table(['指标', '平均差', '场景重采样 95% 区间'], [
        [labels[k], delta(v['superpoint_minus_orb']), f'[{v["scene_bootstrap_95_low"]:+.1f}, {v["scene_bootstrap_95_high"]:+.1f}]']
        for k, v in bootstrap.items()], [195, 90, 218])
    text('表 3 以场景为单位的配对差异与不确定性', 'caption')
    text('三个差异区间均跨过 0，说明当前平均优势对场景选择敏感，不能据此认定一种方法普遍优于另一种。'
         '8 个场景不足以代表全部导航环境，应结合逐场景汇总和失败案例解释结果。')
    page()

    text('7 匹配可视化与失败分析', 'h')
    text('图 3 选用预先固定的 leuven 场景第 1 与第 6 张图像，在原有光照变化上再施加 gamma=2。'
         '绿色为真实几何误差小于 3 像素的对应，红色为错误对应；固定等间隔展示最多 80 条线，未仅挑选正确匹配。')
    for method in ['ORB', 'SuperPoint']:
        r = sample('leuven', 6, 'gamma', 2, method)
        figure(RESULTS / 'matches' / f'leuven_6_gamma_2_{method}.png',
               f'{method} 正确 {r["n_correct"]}/{r["n_matches"]} 几何估计成功 {"是" if float(r["success_3px"]) else "否"}',
               width=490, max_height=188)
    text('图 3 同一困难光照图像对上的两种方法', 'caption')
    rows_case = []
    for scene, kind, level, label in [('bark', 'clean', 0, 'bark 1–6 原始'), ('trees', 'blur', 2, 'trees 1–6 附加模糊')]:
        for method in ['ORB', 'SuperPoint']:
            r = sample(scene, 6, kind, level, method)
            e = float(r['corner_error_px'])
            rows_case.append([label, method, f'{r["n_correct"]}/{r["n_matches"]}', f'{e:.1f}' if math.isfinite(e) else '估计失败', '是' if float(r['success_3px']) else '否'])
    table(['场景条件', '方法', '正确/全部', '角点误差 px', '成功'], rows_case, [155, 85, 90, 105, 68])
    text('表 4 固定困难图像对的几何估计结果', 'caption')
    text('表 4 中 bark 的困难尺度变化使两种方法均失败；trees 的指定模糊图像对中，SuperPoint 的正确匹配数更少，且两种方法均未达到成功标准。'
         '这说明模糊组的平均优势也不代表每个样本都胜出。强模糊削弱局部结构、尺度变化或重复纹理造成歧义，是合理的失败机制，'
         '但本实验未对每个错误逐一作因果标注。'
         '几何估计还受正确点空间分布影响：即使存在若干正确对应，集中在小区域也可能无法稳定约束整幅图的映射。'
         '因此，后续可加入点分布覆盖度、匹配置信度过滤或学习式匹配器，并用独立验证场景确定参数。')
    page()

    text('8 结论与改进方向', 'h')
    text(f'本文完成了传统与学习式特征的统一前端评测。在所测 8 个场景和 360 个条件下，'
         f'ORB 与 SuperPoint 的匹配正确率分别为 {num(orb["precision_pct"])}% 和 {num(sp["precision_pct"])}%，'
         f'几何估计成功率分别为 {num(orb["success3_pct"])}% 和 {num(sp["success3_pct"])}%。'
         '实验说明前端选择应同时检查干扰条件、有效对应数量、几何可靠性和计算预算。'
         '关键点消融与场景重采样为平均指标提供了额外解释，而不能用单张漂亮匹配图替代定量验证。')
    text('<b>局限。</b> 数据规模较小，并以可由单应矩阵描述的图像为主。人工 Gamma 变化没有模拟低照噪声，高斯模糊没有完整模拟方向性运动模糊。'
         '统一近邻规则便于对照，但不是各方法分别优化后的最佳版本。参数、640 像素尺度和几何误差阈值也会影响结论。'
         '本文没有评测三维相对位姿、轨迹误差、实际导航成功率或 GPU 加速性能。')
    text('<b>后续方向。</b> 可先增加独立场景和真实夜间、运动模糊数据，检验当前观察是否稳定；'
         '然后在独立验证集上比较匹配过滤与空间覆盖策略，或引入学习式匹配器。'
         '若进一步服务于导航，应在带相机标定与位姿真值的序列上测量相对位姿与轨迹误差，再讨论系统收益。')
    text('9 复现与来源说明', 'h')
    text(f'随附项目包含数据准备、评测与分析脚本，1200 条原始记录、配置、汇总表和图像。'
         f'本次主实验与消融的实际执行时间为 {run["wall_seconds"] / 60:.1f} 分钟，不含首次安装与下载。'
         f'SuperPoint 来源提交版本为 {manifest["superpoint_commit"][:12]}；下载来源和 SHA-256 保存在 asset_manifest.json。'
         '原始实现仅增加 tensor-only 权重加载，并显式设置旧版描述子采样坐标约定；修改记录与原文件分别保留。')
    text('网络、权重与数据归原作者所有，遵循各自原始授权；第三方下载文件不随代码包分发。'
         'AI 工具用于代码编写、运行排错、结果整理和报告起草。提交者应亲自复现小样例、核对数据并理解方法和结论。'
         '本项目的工作内容是评测协议实现、受控实验、关键点消融、可视化与分析，不将预训练网络或公开数据作为原创贡献。')
    text('参考文献', 'h')
    references = [
        '[1] Rublee E, Rabaud V, Konolige K, Bradski G. ORB: An efficient alternative to SIFT or SURF. ICCV, 2011: 2564–2571.',
        '[2] DeTone D, Malisiewicz T, Rabinovich A. SuperPoint: Self-Supervised Interest Point Detection and Description. CVPR Workshops, 2018: 224–236. arXiv:1712.07629.',
        '[3] Mikolajczyk K, Tuytelaars T, Schmid C, et al. A Comparison of Affine Region Detectors. IJCV, 2005, 65: 43–72. 数据：https://www.robots.ox.ac.uk/~vgg/research/affine/',
        '[4] Fischler M A, Bolles R C. Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. Communications of the ACM, 1981, 24(6): 381–395.',
        '[5] SuperPoint 原作者代码与权重：https://github.com/magicleap/SuperPointPretrainedNetwork。访问日期：2026 年 11 月 19 日。',
    ]
    for reference in references:
        text(reference, 'small')

    pdf_path = OUTPUT / '视觉导航特征匹配课程报告初稿.pdf'
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont('Chinese', 8)
        canvas.setFillColor(colors.HexColor('#555555'))
        canvas.drawString(46, 25, '深度学习课程设计  2026 秋季')
        canvas.drawRightString(A4[0] - 46, 25, str(doc.page))
        canvas.restoreState()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=46, rightMargin=46,
                            topMargin=38, bottomMargin=42,
                            title='光照变化与模糊条件下视觉导航前端特征匹配评估', author='待填写')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    (OUTPUT / '视觉导航特征匹配课程报告初稿.md').write_text('\n'.join(markdown), encoding='utf-8')
    print(pdf_path)


if __name__ == '__main__':
    main()
