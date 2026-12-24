from pathlib import Path
import json, numpy as np, hashlib
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
s=read('T4/evaluation_test/scores.json')
v=read('T4/evaluation_val/scores.json')
check=read('checks/verification.json')
def nums(x,d=2):return ' / '.join(f'{a:.{d}f}' for a in x)
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
def row(label,m):
    return [label,nums(m['rmse']),nums(m['r2'],4),nums(m['nrmse'])]
def curve(a,j):
    cols=[1+j,7+j,16+j]
    colors=['#142e46','#e06820','#008b83']
    low,high=np.nanmin(a[:,cols]),np.nanmax(a[:,cols])
    h='<svg viewBox="0 0 930 144" style="width:100%"><g font-size="12" fill="#455b70">'
    for z in [0,.5,1]:
        y=119-z*102
        h+=f'<text x="52" y="{y+4}" text-anchor="end">{low+z*(high-low):.0f}</text><path d="M60 {y}h850" stroke="#dce4ed"/>'
    for t in range(1,10):
        x=60+850*(t-.1)/9.799
        h+=f'<text x="{x}" y="138">{t}s</text>'
    for c,color in zip(cols,colors):
        pts=' '.join(f'{60+850*i/9799:.1f},{119-102*(a[i,c]-low)/(high-low):.1f}' for i in range(0,len(a),5) if np.isfinite(a[i,c]))
        h+=f'<polyline fill="none" stroke="{color}" stroke-width="1.45" points="{pts}"/>'
    return h+'</g></svg>'
h="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>绝缘箱带载逆动力学训练</title>
<style>body{background:#f2f6fa;color:#16354c;font:16px/1.75 'Microsoft YaHei',sans-serif;margin:0}main{max-width:1100px;margin:auto;padding:32px 4%;background:white}h1,h2{line-height:1.35}h2{margin-top:32px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px 6px;text-align:left;border-bottom:1px solid #dbe2ea}th{background:#17394e;color:white}p{margin:12px 0}b,a{color:#087a76}aside{background:#eaf6f4;padding:16px 20px;border-left:5px solid #008b83}summary{cursor:pointer;font-weight:bold;padding:12px;background:#f1f5f9}details{margin:12px 0}svg{display:block}code{background:#f2f6fa}small{color:#4b6172}</style><main>
<small>LNG　/　2026-12-18　/　AC · AF · BD</small>
<h1>绝缘箱带载逆动力学训练</h1>
<aside>V5 基础 PINN 和 T4 残差重构在保留测试集通过原项目数值验收，停止迭代。推荐以 <a href="best_model/base.pt">base.pt</a> 进行独立预测。T4 依赖驱动反馈，仅供离线分析。</aside>
<p>按本批 12 条均为约 70 kg、同一装配、自由空间运动处理。CSV 未提供实际质量、真空、温度或外部接触标志。模型学习带载总驱动力，无法单独证实摩擦参数、重心或外力准确性。</p>
<h2>01　未参与选型的三条测试轨迹</h2>
<p>数值顺序均为 AC / AF / BD，RMSE 单位依次为 N·m、N·m、N。NRMSE 为 RMSE 除以同组实测极差。基础模型按 29,400 个样本评价，119 点窗口重构按 29,046 个有效端点评价。</p>"""
headers=['模型与样本','RMSE','R²','NRMSE (%)']
h+=table(headers,[row(n,s['pooled'][k]) for n,k in [('空载权重直接预测','unloaded'),('V5 全长','pinn'),('V5 对齐端点','aligned'),('T4 历史反馈重构','tcn')]])
pers=np.sqrt(np.mean(np.square(list(check['persistence_rmse'].values())),0))
h+=f"""<p><b>简单对照</b>　直接将 10 ms 前的实测残差加到当前 PINN 输出，端点 RMSE 为 {nums(pers)}，三轴均优于 T4。该对照在最终验收后计算，没有据此调参。滤波为离线双向，时间相关性强，重构分数不能推断实时能力。</p>
<p>V5 各轴峰值绝对误差为 {nums(s['pooled']['pinn']['peak'])}。这些量是驱动侧广义力误差，不能直接解释为末端接触压力。数据没有独立接触力真值，不能据此确定挤压限值。</p>"""
h+=table(headers,[row(n[-2:]+' · '+label,s[n][k]) for n in sorted(check['persistence_rmse']) for label,k in [('V5','pinn'),('T4','tcn')]])
h+='<p>沿用 12 月 13 日项目验收标准。基础模型逐轴总体 R² ≥ 0.90，NRMSE ≤ 10%，每条逐轴 R² ≥ 0.80。重构逐轴总体 R² ≥ 0.95，NRMSE ≤ 7%，同端点 RMSE 低于基础模型。验证集和测试集均通过。</p><h2>02　训练过程与验证集选型</h2>'
rows=[]
for pair,t in [('V4 + T2','T2'),('V5 + T3','T3'),('V5 + T4','T4')]:
    r=read(t+'/report.json')
    rows.append([pair,r['best_epoch'],nums(r['val']['base_same_endpoints']['rmse']),nums(r['val']['pooled']['rmse'])])
h+=table(['轮次','TCN 最佳轮','基础 RMSE · 同端点','重构 RMSE'],rows)
h+="""
<p>第一轮沿用已有网络结构在带载数据上重新训练，BD 重构误差上升。第二轮迁移空载刚体网络并继续优化，按原 PLC 几何计算 70 kg 在 E 点的 AC 和 BD 重力增量。AF 增量采用可学习的正余弦力臂。摩擦项加入低速平滑与位置相关正增益，使用训练集逐轴标准差缩放的均方损失。T3 的 AC 重构误差略升。</p>
<p>第三轮固定 V5，双分支 TCN 用 9 个状态和滞后 10 个采样点的三轴残差替代原来的状态与当下实测驱动力输入。窗口不跨轨迹，前 10 个历史输入补零，前 118 个端点无重构值。结构和输入已偏离原论文。T4 依赖实测历史，可能吸收接触力。</p>
<p>训练 01、04、06、07、08、10、12，验证 03、05，测试 02、09、11。沿用空载轨迹编号划分，部分编号对应的中心姿态已有变化。12 万原始点均通过 1 ms 等间隔、数值和力矩换算检查。5 阶 50 Hz 双向低通，中心差分求导，首尾各去掉 100 点，保留 117,600 点。基础网络按 200 Hz 训练，TCN 用 1000 Hz。三轴符号为 −1、−1、+1。BD 的原始反馈峰值达到额定值的 111.9%，未裁剪。</p>
<h2>03　测试轨迹对照</h2>
<p><strong>深蓝为实测</strong>　<span style="color:#e06820">橙色为基础 PINN</span>　<b>绿色为 TCN 重构</b>　曲线每 5 点绘制一次，指标用完整采样点计算。</p>"""
for n in sorted(check['persistence_rmse']):
    csv='T4/evaluation_test/'+n+'.csv'
    a=np.loadtxt(csv,delimiter=',',skiprows=1)
    h+='<details '+('open' if n=='trial_02' else '')+'><summary>轨迹 '+n[-2:]+'</summary>'
    for j,label in enumerate(['AC · N·m','AF · N·m','BD · N']): h+='<b>'+label+'</b>'+curve(a,j)
    h+=f'<a href="{csv}">逐点数据 CSV</a></details>'
h+='<p><a href="README.md">使用及复现说明</a>　<a href="T4/evaluation_test/scores.json">测试指标</a>　<a href="checks/verification.json">复核记录</a></p></main></html>'
Path('report.html').write_text(h,encoding='utf8')

