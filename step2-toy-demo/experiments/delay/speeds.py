"""外围电路的三组速度(设计 2026-12-29-delay-design.md 改正第 6 条):在跑缩短读窗的轴(stress4.py 的 tw_*、twf_*)之前定好并提交,看到结果之后不改。

每组的数都是绝对值,读窗缩短时不变。都取典型工艺、27 °C;最慢的角(ss、125 °C)里放大器慢 1.6–2 倍,比较器慢约 1.3 倍(各自的 json)。
  tau_ns     位线到膜电容的时间常数。慢、中 = 这里搭的两种 GF180 放大器(results/delay/amp.json),取最慢的情况:
               slow 55.4:每条位线 60 µW 的,从 0 走 1 µA 的一步(2.5 mS 的位线;在真实的小块上折合 18 ns,全是大电导的一列 30–40 ns);
               mid 5.7:每条位线 1.13 mW 的,在全是大电导的一列上折合的值(普通的列 1.3–1.8 ns;核对时改掉一处小错之后这一列是 5.1,没有跟着改,偏保守)。
             真实的放大器不是一个时间常数:读完马上比较时按上面折合,停一个读窗再比较时剩下的比公式多,所以 lateg 轴的上限对它们偏乐观。
             快 = 文献里 274 MHz 的运放(180 nm,arXiv 1505.07814)按 1/(2πf) 折合,没有在阵列上仿真过。
  slot_ns    比一次、减一次最短要多久(results/delay/comparator.json,T = 4、典型、误差 ≤ 2%;T = 8 是 1.6)。时间越短,晚到的电荷越来不及,所以算准确率时用它,偏严。
  slot_time_ns  算一个词的时间用的:1.8 要时钟和偏置都很准,时钟差 ±0.05 ns 还过得去要 4–4.5 ns(ss、125 °C 是 6)。只用来算时间,不影响 tw_*、twf_*。
  stop_ns    读完停多久再比较:0。停一个读窗的好处另见 lateg 轴。
  width_ns   所有脉冲都短这么多(results/delay/row_driver.json 加核对时补的角:所有角和真实的行里 −0.027 到 +0.045)。
  row_ns     每行一个固定随机量的标准差:驱动器失配只有约 0.001,主要是产生脉冲的那一级。slow 0.22 = 65 nm 电压转时间的电路(蒙特卡洛),mid、fast 0.05 = 数字转时间的一级。
  leak_ns    泄漏窗短这么多:取和 row_ns 一样。
  noise_mV   比较器每次的随机噪声:文献实测 0.4–0.45(65 nm),这里没有仿真过,取 0.5。
  short      每次减阈值少减的比例:比较器的仿真里减完 T 次一共差 ≤ 2% 个台阶,合每次 ≤ 0.5%(每个神经元的电荷包自己的失配约 0.3%,也在这个量级)。
换算用的比例(也是假设):
  V_THETA    膜上一个满幅阈值 θ(= T 个台阶)的电压 0.15 V:放大器的复制只在膜电压 ±0.3 V 以内准,正好装下 ±2θ。比较器的仿真用的是 0.8 V,那里一个台阶是 0.1–0.2 V。
  COPY       膜上的电流是位线的 1/10。100 ns 的读窗、推荐的线时膜电容 = 36–118 pC / 10 / 0.15 V = 24–79 pF,10 ns 时 2.4–7.9 pF。
  REF_NS     N1 里其余误差的大小当作是 100 ns 读窗时的。
"""
V_THETA, COPY, REF_NS = 0.15, 0.1, 100.0
OWN_NS = 0.07                                   # 阵列自己的(array_tran.json,每只忆阻器 1 fF)
RC_NEURON, RC_MEM = 1.0, 1.4427                 # 泄漏窗的 RC,以读窗为 1(跟着读窗缩)
_SAME = dict(slot_ns=1.8, slot_time_ns=4.5, stop_ns=0.0, width_ns=0.03, noise_mV=0.5, short=0.005)
GROUPS = {
    "slow": dict(tau_ns=55.4, row_ns=0.22, leak_ns=0.22, **_SAME),
    "mid": dict(tau_ns=5.7, row_ns=0.05, leak_ns=0.05, **_SAME),
    "fast": dict(tau_ns=0.6, row_ns=0.05, leak_ns=0.05, **_SAME),
}


def fields(group, tw, base, fixed_cap):
    """读窗 tw(ns)时加在 base 上的误差。fixed_cap = False:膜电容跟着读窗缩,一个阈值的电压不变,其余误差的相对值也不变;
    True:膜电容固定在 100 ns 那么大,信号按 tw/100 变小,读噪声、阈值失配、比较器的失调和噪声都相对放大(比 100 ns 长时不缩小);嵌入表用 4 倍长的读窗,所以到 25 ns 才开始放大。"""
    g, emb = GROUPS[group], 4.0
    k, k_emb = (max(1.0, REF_NS / tw), max(1.0, REF_NS / (emb * tw))) if fixed_cap else (1.0, 1.0)
    out = dict(late_tau=(g["tau_ns"] + OWN_NS) / tw, late_gap=g["stop_ns"] / tw, cmp_slot=g["slot_ns"] / tw, pulse=-g["width_ns"] / tw, pulse_row=g["row_ns"] / tw,
               cmp_noise=g["noise_mV"] * 1e-3 / V_THETA * k, reset_short=g["short"], leak_shift=-g["leak_ns"] / (RC_NEURON * tw), leak_shift_mem=-g["leak_ns"] / (RC_MEM * tw),
               emb_long=emb, emb_ref=True)
    if fixed_cap:
        emb_noise = base.read_noise if base.emb_read_noise is None else base.emb_read_noise
        out.update(read_noise=base.read_noise * k, emb_read_noise=emb_noise * k_emb, thr_sigma=base.thr_sigma * k, offset=base.offset * k_emb)
    return out
