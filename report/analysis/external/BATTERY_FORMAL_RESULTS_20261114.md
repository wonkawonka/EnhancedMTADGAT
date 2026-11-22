<!-- three-seed-summary-start -->
| 三种子统计（2026-11-15） | 规则 / 状态 |
|---|---|
| 统计种子 | 3407、42、2026；不含本地3408 |
| 统计方式 | 均值 ± 样本标准差（ddof=1）；只汇总3/3齐全单元 |
| 已核验 | 99/99项：3407为33/33，42为33/33，2026为33/33 |
| 最优加粗 | 各表各数据集指标的最高均值；FPR取最低；只在已齐全单元中比较，不代表显著优势 |
| 续跑 | [种子42六项续跑已完成](https://www.kaggle.com/code/daisychen2/battery-formal-seed42-resume-20261115)；2项恢复、4项首次运行，协议和累计轮数不变 |
| 原始结果 | [99项单种子指标CSV](/home/chenmj/projects/EnhancedMTADGAT/runs/kaggle_downloads/battery_multiseed_20261115/verified_results.csv)；下方保留3407及本地3408表 |

| 任务号 | 种子 | scriptVersionId | 完成 / 计划 |
|---|---:|---|---|
| K1 | 3407 | 369230747 | 16/16 |
| K2 | 3407 | 369230757 | 16/17 |
| S42A | 42 | 369406379 | 16/16 |
| S42B | 42 | 369406388 | 11/17 |
| S2026A | 2026 | 369406404 | 16/16 |
| S2026B | 2026 | 369406426 | 17/17 |
| K3 | 3407 | 369359921 | 1/1 |
| S42C | 42 | 369590474 | 6/6 |

<table>
  <thead>
    <tr><th rowspan="2">对比模型（三种子均值 ± 标准差）</th><th colspan="6">LFP</th><th colspan="6">NCM</th><th colspan="6">Brand1</th></tr>
    <tr>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr><th scope="row">RCR Scale（完整）</th>
      <td style="border-left: 2px solid #999;">0.8379 ± 0.0071〔K2/S42B/S2026B〕</td>
      <td>0.8110 ± 0.0050〔K2/S42B/S2026B〕</td>
      <td><strong>0.8954 ± 0.0076</strong>〔K2/S42B/S2026B〕</td>
      <td>0.3293 ± 0.0293〔K2/S42B/S2026B〕</td>
      <td>0.4810 ± 0.0310〔K2/S42B/S2026B〕</td>
      <td><strong>0.0482 ± 0.0057</strong>〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8494 ± 0.0173</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.7902 ± 0.0253</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.9202 ± 0.0046</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.4754 ± 0.0374</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.6263 ± 0.0311</strong>〔K2/S42B/S2026B〕</td>
      <td>0.0515 ± 0.0070〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8492 ± 0.0098</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7902 ± 0.0130</strong>〔K1/S42A/S2026A〕</td>
      <td>0.8814 ± 0.0591〔K1/S42A/S2026A〕</td>
      <td><strong>0.6333 ± 0.0333</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7354 ± 0.0050</strong>〔K1/S42A/S2026A〕</td>
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">MTAD-GAT（ML4ITS）</th>
      <td style="border-left: 2px solid #999;">0.7278 ± 0.0063〔K1/S42A/S2026A〕</td>
      <td>0.6422 ± 0.0140〔K1/S42A/S2026A〕</td>
      <td>0.8413 ± 0.0018〔K1/S42A/S2026A〕</td>
      <td>0.2342 ± 0.0099〔K1/S42A/S2026A〕</td>
      <td>0.3663 ± 0.0121〔K1/S42A/S2026A〕</td>
      <td>0.0553 ± 0.0024〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7635 ± 0.0123〔K1/S42A/S2026A〕</td>
      <td>0.7208 ± 0.0105〔K1/S42A/S2026A〕</td>
      <td>0.8628 ± 0.0234〔K1/S42A/S2026A〕</td>
      <td>0.1955 ± 0.0251〔K1/S42A/S2026A〕</td>
      <td>0.3184 ± 0.0341〔K1/S42A/S2026A〕</td>
      <td>0.0385 ± 0.0058〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.8210 ± 0.0147〔K2/S42B/S2026B〕</td>
      <td>0.7638 ± 0.0107〔K2/S42B/S2026B〕</td>
      <td><strong>0.9028 ± 0.0293</strong>〔K2/S42B/S2026B〕</td>
      <td>0.5111 ± 0.0770〔K2/S42B/S2026B〕</td>
      <td>0.6503 ± 0.0607〔K2/S42B/S2026B〕</td>
      <td>0.0476 ± 0.0165〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">TranAD（作者版）</th>
      <td style="border-left: 2px solid #999;">0.7765 ± 0.0119〔K1/S42A/S2026A〕</td>
      <td>0.7169 ± 0.0241〔K1/S42A/S2026A〕</td>
      <td>0.8483 ± 0.0064〔K1/S42A/S2026A〕</td>
      <td>0.3224 ± 0.0045〔K1/S42A/S2026A〕</td>
      <td>0.4672 ± 0.0057〔K1/S42A/S2026A〕</td>
      <td>0.0721 ± 0.0025〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.8295 ± 0.0032〔K1/S42A/S2026A〕</td>
      <td>0.7658 ± 0.0025〔K1/S42A/S2026A〕</td>
      <td>0.9171 ± 0.0041〔K1/S42A/S2026A〕</td>
      <td>0.4418 ± 0.0027〔K1/S42A/S2026A〕</td>
      <td>0.5964 ± 0.0018〔K1/S42A/S2026A〕</td>
      <td>0.0497 ± 0.0029〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7791 ± 0.0108〔K2/S42B/S2026B〕</td>
      <td>0.7340 ± 0.0083〔K2/S42B/S2026B〕</td>
      <td>0.8722 ± 0.0048〔K2/S42B/S2026B〕</td>
      <td>0.4556 ± 0.0192〔K2/S42B/S2026B〕</td>
      <td>0.5984 ± 0.0179〔K2/S42B/S2026B〕</td>
      <td>0.0571 ± 0.0000〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">Anomaly Transformer</th>
      <td style="border-left: 2px solid #999;">0.7372 ± 0.0420〔K1/S42A/S2026A〕</td>
      <td>0.6777 ± 0.0858〔K1/S42A/S2026A〕</td>
      <td>0.8268 ± 0.0109〔K1/S42A/S2026A〕</td>
      <td>0.2083 ± 0.0445〔K1/S42A/S2026A〕</td>
      <td>0.3313 ± 0.0568〔K1/S42A/S2026A〕</td>
      <td>0.0543 ± 0.0089〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7713 ± 0.0835〔K2/S42C/S2026B〕</td>
      <td>0.7065 ± 0.0808〔K2/S42C/S2026B〕</td>
      <td>0.8729 ± 0.0562〔K2/S42C/S2026B〕</td>
      <td>0.3078 ± 0.1559〔K2/S42C/S2026B〕</td>
      <td>0.4424 ± 0.1879〔K2/S42C/S2026B〕</td>
      <td>0.0473 ± 0.0070〔K2/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8079 ± 0.0157〔K1/S42A/S2026A〕</td>
      <td>0.7597 ± 0.0148〔K1/S42A/S2026A〕</td>
      <td>0.8783 ± 0.1126〔K1/S42A/S2026A〕</td>
      <td>0.5889 ± 0.1171〔K1/S42A/S2026A〕</td>
      <td>0.6930 ± 0.0515〔K1/S42A/S2026A〕</td>
      <td>0.0857 ± 0.0857〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">DCdetector</th>
      <td style="border-left: 2px solid #999;">0.5434 ± 0.0084〔K2/S42B/S2026B〕</td>
      <td>0.5129 ± 0.0051〔K2/S42B/S2026B〕</td>
      <td>0.4421 ± 0.0495〔K2/S42B/S2026B〕</td>
      <td>0.0366 ± 0.0073〔K2/S42B/S2026B〕</td>
      <td>0.0676 ± 0.0131〔K2/S42B/S2026B〕</td>
      <td>0.0572 ± 0.0004〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.6021 ± 0.0048〔K3/S42C/S2026B〕</td>
      <td>0.5738 ± 0.0070〔K3/S42C/S2026B〕</td>
      <td>0.5680 ± 0.0169〔K3/S42C/S2026B〕</td>
      <td>0.0568 ± 0.0035〔K3/S42C/S2026B〕</td>
      <td>0.1033 ± 0.0060〔K3/S42C/S2026B〕</td>
      <td>0.0537 ± 0.0007〔K3/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.4562 ± 0.0256〔K2/S42B/S2026B〕</td>
      <td>0.4619 ± 0.0243〔K2/S42B/S2026B〕</td>
      <td>0.2500 ± 0.2500〔K2/S42B/S2026B〕</td>
      <td>0.0222 ± 0.0192〔K2/S42B/S2026B〕</td>
      <td>0.0404 ± 0.0351〔K2/S42B/S2026B〕</td>
      <td>0.0476 ± 0.0330〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">OmniAnomaly（发布版移植）</th>
      <td style="border-left: 2px solid #999;">0.7428 ± 0.0355〔K1/S42A/S2026A〕</td>
      <td>0.6874 ± 0.0636〔K1/S42A/S2026A〕</td>
      <td>0.8383 ± 0.0180〔K1/S42A/S2026A〕</td>
      <td>0.2305 ± 0.0112〔K1/S42A/S2026A〕</td>
      <td>0.3614 ± 0.0125〔K1/S42A/S2026A〕</td>
      <td>0.0559 ± 0.0094〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.5797 ± 0.0193〔K1/S42A/S2026A〕</td>
      <td>0.5243 ± 0.0238〔K1/S42A/S2026A〕</td>
      <td>0.6222 ± 0.0671〔K1/S42A/S2026A〕</td>
      <td>0.0515 ± 0.0057〔K1/S42A/S2026A〕</td>
      <td>0.0951 ± 0.0105〔K1/S42A/S2026A〕</td>
      <td>0.0389 ± 0.0068〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.4528 ± 0.0573〔K2/S42B/S2026B〕</td>
      <td>0.4133 ± 0.0338〔K2/S42B/S2026B〕</td>
      <td>0.4286 ± 0.5151〔K2/S42B/S2026B〕</td>
      <td>0.0444 ± 0.0385〔K2/S42B/S2026B〕</td>
      <td>0.0777 ± 0.0678〔K2/S42B/S2026B〕</td>
      <td>0.0667 ± 0.0719〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">Isolation Forest</th>
      <td style="border-left: 2px solid #999;">0.7142 ± 0.0079〔K1/S42A/S2026A〕</td>
      <td>0.6521 ± 0.0101〔K1/S42A/S2026A〕</td>
      <td>0.8238 ± 0.0042〔K1/S42A/S2026A〕</td>
      <td>0.2092 ± 0.0115〔K1/S42A/S2026A〕</td>
      <td>0.3335 ± 0.0151〔K1/S42A/S2026A〕</td>
      <td>0.0559 ± 0.0016〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.5569 ± 0.0081〔K2/S42C/S2026B〕</td>
      <td>0.5186 ± 0.0070〔K2/S42C/S2026B〕</td>
      <td>0.5041 ± 0.0446〔K2/S42C/S2026B〕</td>
      <td>0.0275 ± 0.0016〔K2/S42C/S2026B〕</td>
      <td>0.0522 ± 0.0032〔K2/S42C/S2026B〕</td>
      <td><strong>0.0338 ± 0.0040</strong>〔K2/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.4858 ± 0.0168〔K2/S42C/S2026B〕</td>
      <td>0.4479 ± 0.0155〔K2/S42C/S2026B〕</td>
      <td>0.7778 ± 0.1925〔K2/S42C/S2026B〕</td>
      <td>0.0556 ± 0.0192〔K2/S42C/S2026B〕</td>
      <td>0.1023 ± 0.0327〔K2/S42C/S2026B〕</td>
      <td><strong>0.0190 ± 0.0165</strong>〔K2/S42C/S2026B〕</td>
    </tr>
    <tr><th scope="row">Deep SVDD（项目 MLP 适配）</th>
      <td style="border-left: 2px solid #999;"><strong>0.8562 ± 0.0173</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.8390 ± 0.0362</strong>〔K1/S42A/S2026A〕</td>
      <td>0.8838 ± 0.0118〔K1/S42A/S2026A〕</td>
      <td><strong>0.4024 ± 0.0200</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.5527 ± 0.0172</strong>〔K1/S42A/S2026A〕</td>
      <td>0.0665 ± 0.0103〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.6111 ± 0.0034〔K2/S42C/S2026B〕</td>
      <td>0.5580 ± 0.0049〔K2/S42C/S2026B〕</td>
      <td>0.6571 ± 0.0225〔K2/S42C/S2026B〕</td>
      <td>0.0563 ± 0.0091〔K2/S42C/S2026B〕</td>
      <td>0.1036 ± 0.0157〔K2/S42C/S2026B〕</td>
      <td>0.0363 ± 0.0023〔K2/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8237 ± 0.0194〔K1/S42A/S2026A〕</td>
      <td>0.7673 ± 0.0216〔K1/S42A/S2026A〕</td>
      <td>0.8881 ± 0.0433〔K1/S42A/S2026A〕</td>
      <td>0.5889 ± 0.0839〔K1/S42A/S2026A〕</td>
      <td>0.7043 ± 0.0513〔K1/S42A/S2026A〕</td>
      <td>0.0667 ± 0.0330〔K1/S42A/S2026A〕</td>
    </tr>
  </tbody>
</table>

<table>
  <thead>
    <tr><th rowspan="2">消融方法（三种子均值 ± 标准差）</th><th colspan="6">LFP</th><th colspan="6">NCM</th><th colspan="6">Brand1</th></tr>
    <tr>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr><th scope="row">RCR Scale（完整）</th>
      <td style="border-left: 2px solid #999;"><strong>0.8379 ± 0.0071</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.8110 ± 0.0050</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.8954 ± 0.0076</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.3293 ± 0.0293</strong>〔K2/S42B/S2026B〕</td>
      <td><strong>0.4810 ± 0.0310</strong>〔K2/S42B/S2026B〕</td>
      <td>0.0482 ± 0.0057〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8494 ± 0.0173〔K2/S42B/S2026B〕</td>
      <td>0.7902 ± 0.0253〔K2/S42B/S2026B〕</td>
      <td>0.9202 ± 0.0046〔K2/S42B/S2026B〕</td>
      <td>0.4754 ± 0.0374〔K2/S42B/S2026B〕</td>
      <td>0.6263 ± 0.0311〔K2/S42B/S2026B〕</td>
      <td><strong>0.0515 ± 0.0070</strong>〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0098〔K1/S42A/S2026A〕</td>
      <td>0.7902 ± 0.0130〔K1/S42A/S2026A〕</td>
      <td>0.8814 ± 0.0591〔K1/S42A/S2026A〕</td>
      <td>0.6333 ± 0.0333〔K1/S42A/S2026A〕</td>
      <td>0.7354 ± 0.0050〔K1/S42A/S2026A〕</td>
      <td><strong>0.0762 ± 0.0436</strong>〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">RCR 去变量图</th>
      <td style="border-left: 2px solid #999;">0.8270 ± 0.0289〔K2/S42B/S2026B〕</td>
      <td>0.7982 ± 0.0388〔K2/S42B/S2026B〕</td>
      <td>0.8896 ± 0.0104〔K2/S42B/S2026B〕</td>
      <td>0.2955 ± 0.0137〔K2/S42B/S2026B〕</td>
      <td>0.4436 ± 0.0164〔K2/S42B/S2026B〕</td>
      <td><strong>0.0458 ± 0.0038</strong>〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8589 ± 0.0152</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.8028 ± 0.0208</strong>〔K1/S42A/S2026A〕</td>
      <td>0.9144 ± 0.0050〔K1/S42A/S2026A〕</td>
      <td><strong>0.4981 ± 0.0544</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.6437 ± 0.0448</strong>〔K1/S42A/S2026A〕</td>
      <td>0.0581 ± 0.0082〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.8223 ± 0.0193〔K2/S42C/S2026B〕</td>
      <td>0.7752 ± 0.0248〔K2/S42C/S2026B〕</td>
      <td>0.7822 ± 0.1911〔K2/S42C/S2026B〕</td>
      <td>0.5667 ± 0.0882〔K2/S42C/S2026B〕</td>
      <td>0.6412 ± 0.0234〔K2/S42C/S2026B〕</td>
      <td>0.1714 ± 0.1512〔K2/S42C/S2026B〕</td>
    </tr>
    <tr><th scope="row">RCR 去时间 Transformer</th>
      <td style="border-left: 2px solid #999;">0.8146 ± 0.0208〔K1/S42A/S2026A〕</td>
      <td>0.7887 ± 0.0466〔K1/S42A/S2026A〕</td>
      <td>0.8649 ± 0.0160〔K1/S42A/S2026A〕</td>
      <td>0.2671 ± 0.0548〔K1/S42A/S2026A〕</td>
      <td>0.4063 ± 0.0634〔K1/S42A/S2026A〕</td>
      <td>0.0519 ± 0.0097〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7574 ± 0.0544〔K2/S42B/S2026B〕</td>
      <td>0.7179 ± 0.0392〔K2/S42B/S2026B〕</td>
      <td>0.8128 ± 0.0702〔K2/S42B/S2026B〕</td>
      <td>0.2112 ± 0.1306〔K2/S42B/S2026B〕</td>
      <td>0.3252 ± 0.1633〔K2/S42B/S2026B〕</td>
      <td>0.0524 ± 0.0121〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.6523 ± 0.0889〔K1/S42A/S2026A〕</td>
      <td>0.6165 ± 0.0700〔K1/S42A/S2026A〕</td>
      <td>0.7333 ± 0.0667〔K1/S42A/S2026A〕</td>
      <td>0.2778 ± 0.1836〔K1/S42A/S2026A〕</td>
      <td>0.3811 ± 0.2262〔K1/S42A/S2026A〕</td>
      <td><strong>0.0762 ± 0.0436</strong>〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">RCR 去校准（同权重）</th>
      <td style="border-left: 2px solid #999;">0.8279 ± 0.0266〔K2/S42B/S2026B〕</td>
      <td>0.7874 ± 0.0563〔K2/S42B/S2026B〕</td>
      <td>0.8914 ± 0.0117〔K2/S42B/S2026B〕</td>
      <td>0.3162 ± 0.0215〔K2/S42B/S2026B〕</td>
      <td>0.4665 ± 0.0226〔K2/S42B/S2026B〕</td>
      <td>0.0484 ± 0.0076〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0217〔K2/S42B/S2026B〕</td>
      <td>0.7911 ± 0.0300〔K2/S42B/S2026B〕</td>
      <td><strong>0.9206 ± 0.0035</strong>〔K2/S42B/S2026B〕</td>
      <td>0.4894 ± 0.0507〔K2/S42B/S2026B〕</td>
      <td>0.6381 ± 0.0433〔K2/S42B/S2026B〕</td>
      <td>0.0524 ± 0.0033〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8512 ± 0.0080</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7921 ± 0.0093</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.8843 ± 0.0597</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.6556 ± 0.0192</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7518 ± 0.0100</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.0762 ± 0.0436</strong>〔K1/S42A/S2026A〕</td>
    </tr>
  </tbody>
</table>

<!-- three-seed-summary-end -->

| 任务 | 版本 / scriptVersionId | 已完成 | 会话耗时 | 状态 |
|---|---|---:|---:|---|
| K1 | v1 / 369230747 | 16/16 | 8小时26分 | 完成并核验 |
| K2 | v1 / 369230757 | 16/17 | 10小时00分 | NCM DCdetector 在第3轮2446/10214步暂停 |
| K3 | v1 / 369359921 | 1/1 | 续跑完成 | 从 K2 完整恢复；累计效率计入对应单元 |

| 评价规则 | 本轮口径 |
|---|---|
| 数据与种子 | LFP、NCM、Brand1；seed=3407；已确认冻结协议 |
| 评价粒度 | LFP/NCM：片段；Brand1：实体 |
| 阈值 | 每模型正常验证对象分数 P95 |
| 数值来源 | K1/K2/K3 原配置结果；Brand1单种子对比已恢复为原RCR〔K1〕，与三种子及消融表配置一致 |
| Brand1采用参数 | 原配置：hidden=32、layers=2、ffn_dim=64、heads=4、node_dim=8、lr=0.001、weight_decay=0.0001；原训练及Scale规则不变 |
| 参数记录 | [当前采用配置](/home/chenmj/projects/EnhancedMTADGAT/configs/internal/rcr_adopted_configuration_20261115.json)；原配置与原始结果留档 |
| 替换范围 | 已撤销Brand1 J02单种子替换；三个数据集的正式单种子、三种子、消融及效率表均使用原配置结果 |
| 采用依据 | 用户于2026-11-15决定恢复原配置；J02试验完整留在[调优报告](/home/chenmj/projects/EnhancedMTADGAT/report/analysis/rcr_tuning/RCR_JOINT_SEARCH_20261115.md)，不作为当前采用结果 |
| 加粗 | 各表内、各数据集每指标最优；FPR 越低越好；按未舍入数值判断，不代表显著优势 |

<table>
  <thead>
    <tr>
      <th rowspan="2">对比模型</th>
      <th colspan="6">LFP</th>
      <th colspan="6">NCM</th>
      <th colspan="6">Brand1</th>
    </tr>
    <tr>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row">RCR Scale（完整）</th>
      <td style="border-left: 2px solid #999;">0.8434〔K2〕</td>
      <td>0.8143〔K2〕</td>
      <td><strong>0.8944</strong>〔K2〕</td>
      <td>0.3629〔K2〕</td>
      <td>0.5163〔K2〕</td>
      <td>0.0536〔K2〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8692</strong>〔K2〕</td>
      <td><strong>0.8190</strong>〔K2〕</td>
      <td>0.9161〔K2〕</td>
      <td><strong>0.5178</strong>〔K2〕</td>
      <td><strong>0.6617</strong>〔K2〕</td>
      <td>0.0590〔K2〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8388</strong>〔K1〕</td>
      <td><strong>0.7762</strong>〔K1〕</td>
      <td>0.8636〔K1〕</td>
      <td><strong>0.6333</strong>〔K1〕</td>
      <td><strong>0.7308</strong>〔K1〕</td>
      <td>0.0857〔K1〕</td>
    </tr>
    <tr>
      <th scope="row">MTAD-GAT（ML4ITS）</th>
      <td style="border-left: 2px solid #999;">0.7262〔K1〕</td>
      <td>0.6373〔K1〕</td>
      <td>0.8432〔K1〕</td>
      <td>0.2303〔K1〕</td>
      <td>0.3618〔K1〕</td>
      <td>0.0536〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.7720〔K1〕</td>
      <td>0.7294〔K1〕</td>
      <td>0.8809〔K1〕</td>
      <td>0.1891〔K1〕</td>
      <td>0.3114〔K1〕</td>
      <td><strong>0.0318</strong>〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.8379〔K2〕</td>
      <td><strong>0.7762</strong>〔K2〕</td>
      <td><strong>0.9000</strong>〔K2〕</td>
      <td>0.6000〔K2〕</td>
      <td>0.7200〔K2〕</td>
      <td>0.0571〔K2〕</td>
    </tr>
    <tr>
      <th scope="row">TranAD（作者版）</th>
      <td style="border-left: 2px solid #999;">0.7666〔K1〕</td>
      <td>0.6973〔K1〕</td>
      <td>0.8425〔K1〕</td>
      <td>0.3180〔K1〕</td>
      <td>0.4618〔K1〕</td>
      <td>0.0744〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.8294〔K1〕</td>
      <td>0.7661〔K1〕</td>
      <td><strong>0.9217</strong>〔K1〕</td>
      <td>0.4390〔K1〕</td>
      <td>0.5947〔K1〕</td>
      <td>0.0464〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.7680〔K2〕</td>
      <td>0.7248〔K2〕</td>
      <td>0.8667〔K2〕</td>
      <td>0.4333〔K2〕</td>
      <td>0.5778〔K2〕</td>
      <td>0.0571〔K2〕</td>
    </tr>
    <tr>
      <th scope="row">Anomaly Transformer</th>
      <td style="border-left: 2px solid #999;">0.6919〔K1〕</td>
      <td>0.5908〔K1〕</td>
      <td>0.8268〔K1〕</td>
      <td>0.1709〔K1〕</td>
      <td>0.2832〔K1〕</td>
      <td><strong>0.0448</strong>〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.8371〔K2〕</td>
      <td>0.7736〔K2〕</td>
      <td>0.9102〔K2〕</td>
      <td>0.4374〔K2〕</td>
      <td>0.5909〔K2〕</td>
      <td>0.0537〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.8129〔K1〕</td>
      <td>0.7552〔K1〕</td>
      <td>0.8571〔K1〕</td>
      <td>0.6000〔K1〕</td>
      <td>0.7059〔K1〕</td>
      <td>0.0857〔K1〕</td>
    </tr>
    <tr>
      <th scope="row">DCdetector</th>
      <td style="border-left: 2px solid #999;">0.5407〔K2〕</td>
      <td>0.5122〔K2〕</td>
      <td>0.4277〔K2〕</td>
      <td>0.0343〔K2〕</td>
      <td>0.0635〔K2〕</td>
      <td>0.0574〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.6008〔K3〕</td>
      <td>0.5707〔K3〕</td>
      <td>0.5722〔K3〕</td>
      <td>0.0570〔K3〕</td>
      <td>0.1037〔K3〕</td>
      <td>0.0531〔K3〕</td>
      <td style="border-left: 2px solid #999;">0.4483〔K2〕</td>
      <td>0.4629〔K2〕</td>
      <td>0.0000〔K2〕</td>
      <td>0.0000〔K2〕</td>
      <td>0.0000〔K2〕</td>
      <td><strong>0.0286</strong>〔K2〕</td>
    </tr>
    <tr>
      <th scope="row">OmniAnomaly（发布版移植）</th>
      <td style="border-left: 2px solid #999;">0.7785〔K1〕</td>
      <td>0.7535〔K1〕</td>
      <td>0.8591〔K1〕</td>
      <td>0.2213〔K1〕</td>
      <td>0.3519〔K1〕</td>
      <td>0.0454〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.5731〔K1〕</td>
      <td>0.5149〔K1〕</td>
      <td>0.6387〔K1〕</td>
      <td>0.0527〔K1〕</td>
      <td>0.0974〔K1〕</td>
      <td>0.0371〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.4163〔K2〕</td>
      <td>0.3743〔K2〕</td>
      <td>0.2857〔K2〕</td>
      <td>0.0667〔K2〕</td>
      <td>0.1081〔K2〕</td>
      <td>0.1429〔K2〕</td>
    </tr>
    <tr>
      <th scope="row">Isolation Forest</th>
      <td style="border-left: 2px solid #999;">0.7200〔K1〕</td>
      <td>0.6611〔K1〕</td>
      <td>0.8265〔K1〕</td>
      <td>0.2137〔K1〕</td>
      <td>0.3396〔K1〕</td>
      <td>0.0562〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.5486〔K2〕</td>
      <td>0.5113〔K2〕</td>
      <td>0.4757〔K2〕</td>
      <td>0.0261〔K2〕</td>
      <td>0.0495〔K2〕</td>
      <td>0.0358〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.4887〔K2〕</td>
      <td>0.4600〔K2〕</td>
      <td>0.6667〔K2〕</td>
      <td>0.0667〔K2〕</td>
      <td>0.1212〔K2〕</td>
      <td><strong>0.0286</strong>〔K2〕</td>
    </tr>
    <tr>
      <th scope="row">Deep SVDD（项目 MLP 适配）</th>
      <td style="border-left: 2px solid #999;"><strong>0.8642</strong>〔K1〕</td>
      <td><strong>0.8643</strong>〔K1〕</td>
      <td>0.8826〔K1〕</td>
      <td><strong>0.3866</strong>〔K1〕</td>
      <td><strong>0.5377</strong>〔K1〕</td>
      <td>0.0644〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.6126〔K2〕</td>
      <td>0.5528〔K2〕</td>
      <td>0.6778〔K2〕</td>
      <td>0.0650〔K2〕</td>
      <td>0.1186〔K2〕</td>
      <td>0.0385〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.8140〔K1〕</td>
      <td>0.7476〔K1〕</td>
      <td>0.8571〔K1〕</td>
      <td>0.6000〔K1〕</td>
      <td>0.7059〔K1〕</td>
      <td>0.0857〔K1〕</td>
    </tr>
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th rowspan="2">消融方法</th>
      <th colspan="6">LFP</th>
      <th colspan="6">NCM</th>
      <th colspan="6">Brand1</th>
    </tr>
    <tr>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row">RCR Scale（完整）</th>
      <td style="border-left: 2px solid #999;">0.8434〔K2〕</td>
      <td>0.8143〔K2〕</td>
      <td>0.8944〔K2〕</td>
      <td><strong>0.3629</strong>〔K2〕</td>
      <td><strong>0.5163</strong>〔K2〕</td>
      <td>0.0536〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.8692〔K2〕</td>
      <td>0.8190〔K2〕</td>
      <td>0.9161〔K2〕</td>
      <td>0.5178〔K2〕</td>
      <td>0.6617〔K2〕</td>
      <td>0.0590〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.8388〔K1〕</td>
      <td>0.7762〔K1〕</td>
      <td>0.8636〔K1〕</td>
      <td>0.6333〔K1〕</td>
      <td>0.7308〔K1〕</td>
      <td>0.0857〔K1〕</td>
    </tr>
    <tr>
      <th scope="row">RCR 去变量图</th>
      <td style="border-left: 2px solid #999;"><strong>0.8601</strong>〔K2〕</td>
      <td><strong>0.8422</strong>〔K2〕</td>
      <td><strong>0.9013</strong>〔K2〕</td>
      <td>0.3085〔K2〕</td>
      <td>0.4596〔K2〕</td>
      <td><strong>0.0423</strong>〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.8427〔K1〕</td>
      <td>0.7790〔K1〕</td>
      <td>0.9195〔K1〕</td>
      <td>0.4502〔K1〕</td>
      <td>0.6044〔K1〕</td>
      <td><strong>0.0491</strong>〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.8411〔K2〕</td>
      <td><strong>0.8010</strong>〔K2〕</td>
      <td><strong>1.0000</strong>〔K2〕</td>
      <td>0.4667〔K2〕</td>
      <td>0.6364〔K2〕</td>
      <td><strong>0.0000</strong>〔K2〕</td>
    </tr>
    <tr>
      <th scope="row">RCR 去时间 Transformer</th>
      <td style="border-left: 2px solid #999;">0.7905〔K1〕</td>
      <td>0.7349〔K1〕</td>
      <td>0.8743〔K1〕</td>
      <td>0.3296〔K1〕</td>
      <td>0.4788〔K1〕</td>
      <td>0.0593〔K1〕</td>
      <td style="border-left: 2px solid #999;">0.7089〔K2〕</td>
      <td>0.6804〔K2〕</td>
      <td>0.7451〔K2〕</td>
      <td>0.1417〔K2〕</td>
      <td>0.2381〔K2〕</td>
      <td>0.0603〔K2〕</td>
      <td style="border-left: 2px solid #999;">0.5528〔K1〕</td>
      <td>0.5476〔K1〕</td>
      <td>0.6667〔K1〕</td>
      <td>0.0667〔K1〕</td>
      <td>0.1212〔K1〕</td>
      <td>0.0286〔K1〕</td>
    </tr>
    <tr>
      <th scope="row">RCR 去校准（同权重）</th>
      <td style="border-left: 2px solid #999;">0.7973〔K2〕</td>
      <td>0.7225〔K2〕</td>
      <td>0.8848〔K2〕</td>
      <td>0.3407〔K2〕</td>
      <td>0.4920〔K2〕</td>
      <td>0.0555〔K2〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8732</strong>〔K2〕</td>
      <td><strong>0.8242</strong>〔K2〕</td>
      <td><strong>0.9244</strong>〔K2〕</td>
      <td><strong>0.5471</strong>〔K2〕</td>
      <td><strong>0.6874</strong>〔K2〕</td>
      <td>0.0557〔K2〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8446</strong>〔K1〕</td>
      <td>0.7819〔K1〕</td>
      <td>0.8333〔K1〕</td>
      <td><strong>0.6667</strong>〔K1〕</td>
      <td><strong>0.7407</strong>〔K1〕</td>
      <td>0.1143〔K1〕</td>
    </tr>
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th rowspan="2">模型/消融</th>
      <th colspan="2">LFP</th>
      <th colspan="2">NCM</th>
      <th colspan="2">Brand1</th>
    </tr>
    <tr>
      <th style="border-left: 2px solid #999;">单元耗时(h)</th>
      <th>峰值显存(MiB)</th>
      <th style="border-left: 2px solid #999;">单元耗时(h)</th>
      <th>峰值显存(MiB)</th>
      <th style="border-left: 2px solid #999;">单元耗时(h)</th>
      <th>峰值显存(MiB)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row">RCR Scale（完整）</th>
      <td style="border-left: 2px solid #999;">1.087</td>
      <td>51.0</td>
      <td style="border-left: 2px solid #999;">0.206</td>
      <td>51.0</td>
      <td style="border-left: 2px solid #999;">0.353</td>
      <td>127.2</td>
    </tr>
    <tr>
      <th scope="row">MTAD-GAT（ML4ITS）</th>
      <td style="border-left: 2px solid #999;">3.761</td>
      <td>869.1</td>
      <td style="border-left: 2px solid #999;">3.014</td>
      <td>869.1</td>
      <td style="border-left: 2px solid #999;">6.239</td>
      <td>869.1</td>
    </tr>
    <tr>
      <th scope="row">TranAD（作者版）</th>
      <td style="border-left: 2px solid #999;">1.203</td>
      <td>24.9</td>
      <td style="border-left: 2px solid #999;">0.348</td>
      <td>24.9</td>
      <td style="border-left: 2px solid #999;">1.772</td>
      <td>24.9</td>
    </tr>
    <tr>
      <th scope="row">Anomaly Transformer</th>
      <td style="border-left: 2px solid #999;">0.239</td>
      <td>949.5</td>
      <td style="border-left: 2px solid #999;">0.073</td>
      <td>949.5</td>
      <td style="border-left: 2px solid #999;">2.233</td>
      <td>949.5</td>
    </tr>
    <tr>
      <th scope="row">DCdetector</th>
      <td style="border-left: 2px solid #999;">1.639</td>
      <td>1446.0</td>
      <td style="border-left: 2px solid #999;">1.594</td>
      <td>1486.2</td>
      <td style="border-left: 2px solid #999;">2.642</td>
      <td>1446.0</td>
    </tr>
    <tr>
      <th scope="row">OmniAnomaly（发布版移植）</th>
      <td style="border-left: 2px solid #999;">2.452</td>
      <td>1221.6</td>
      <td style="border-left: 2px solid #999;">1.914</td>
      <td>1221.6</td>
      <td style="border-left: 2px solid #999;">4.078</td>
      <td>1221.6</td>
    </tr>
    <tr>
      <th scope="row">Isolation Forest</th>
      <td style="border-left: 2px solid #999;">0.011</td>
      <td>不适用</td>
      <td style="border-left: 2px solid #999;">0.004</td>
      <td>不适用</td>
      <td style="border-left: 2px solid #999;">0.044</td>
      <td>不适用</td>
    </tr>
    <tr>
      <th scope="row">Deep SVDD（项目 MLP 适配）</th>
      <td style="border-left: 2px solid #999;">0.291</td>
      <td>17.5</td>
      <td style="border-left: 2px solid #999;">0.084</td>
      <td>17.4</td>
      <td style="border-left: 2px solid #999;">0.087</td>
      <td>20.7</td>
    </tr>
    <tr>
      <th scope="row">RCR 去变量图</th>
      <td style="border-left: 2px solid #999;">0.495</td>
      <td>42.6</td>
      <td style="border-left: 2px solid #999;">0.282</td>
      <td>42.6</td>
      <td style="border-left: 2px solid #999;">0.224</td>
      <td>99.2</td>
    </tr>
    <tr>
      <th scope="row">RCR 去时间 Transformer</th>
      <td style="border-left: 2px solid #999;">0.478</td>
      <td>35.1</td>
      <td style="border-left: 2px solid #999;">0.091</td>
      <td>35.1</td>
      <td style="border-left: 2px solid #999;">0.083</td>
      <td>87.9</td>
    </tr>
    <tr>
      <th scope="row">RCR 去校准（同权重）</th>
      <td style="border-left: 2px solid #999;">0.007</td>
      <td>23.3</td>
      <td style="border-left: 2px solid #999;">0.002</td>
      <td>23.3</td>
      <td style="border-left: 2px solid #999;">0.005</td>
      <td>65.7</td>
    </tr>
  </tbody>
</table>

| 3407 可视化 | PNG 预览 | PDF 矢量图 | 内容 |
|---|---|---|---|
| 模型对比 | [PNG](figures/battery_formal_3407_20261114/01_model_comparison.png) | [PDF](figures/battery_formal_3407_20261114/01_model_comparison.pdf) | 三个数据集分栏；AP、AUROC、F1；含已核验的 NCM DCdetector 续跑结果。 |
| 消融指标 | [PNG](figures/battery_formal_3407_20261114/02_ablation_metrics.png) | [PDF](figures/battery_formal_3407_20261114/02_ablation_metrics.pdf) | 完整、去图、去时间 Transformer、同权重去校准。 |
| ROC / PR | [PNG](figures/battery_formal_3407_20261114/03_ablation_roc_pr.png) | [PDF](figures/battery_formal_3407_20261114/03_ablation_roc_pr.pdf) | 同一测试对象上的四组消融曲线；不修改分数或阈值。 |
| 验证曲线 | [PNG](figures/battery_formal_3407_20261114/04_validation_curves.png) | [PDF](figures/battery_formal_3407_20261114/04_validation_curves.pdf) | 全量正常验证损失、所选轮次和实际训练轮数。 |
| 模块收益区间 | [PNG](figures/battery_formal_3407_20261114/05_module_effect_intervals.png) | [PDF](figures/battery_formal_3407_20261114/05_module_effect_intervals.pdf) | 完整减消融；2000次实体成组配对重采样95%区间。固定权重和阈值，不代表三种子波动。 |
| 全部图表 | [ZIP](figures/battery_formal_3407_20261114.zip) | — | 5组图，每组PNG和PDF；附来源核验清单及绘图脚本。 |

<!-- local-seed3408-diagnostic -->
| 本地补充复验 | 说明 |
|---|---|
| 任务 L3408 | seed=3408；9/9完成；总耗时3小时6分 |
| 统计用途 | 本地诊断；不纳入Kaggle 3407/42/2026三种子均值和标准差 |
| 结果核验 | 分数复算、文件哈希、测试对象对齐、去校准与完整模型权重一致均通过 |

<table>
  <thead>
    <tr><th rowspan="2">本地消融方法（3408）</th><th colspan="6">LFP</th><th colspan="6">NCM</th><th colspan="6">Brand1</th></tr>
    <tr>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
      <th style="border-left: 2px solid #999;">AP</th>
      <th>AUROC</th>
      <th>P</th>
      <th>R</th>
      <th>F1</th>
      <th>FPR</th>
    </tr>
  </thead>
  <tbody>
    <tr><th scope="row">RCR Scale（完整）</th>
      <td style="border-left: 2px solid #999;">0.8159〔L3408〕</td>
      <td><strong>0.7907</strong>〔L3408〕</td>
      <td>0.8650〔L3408〕</td>
      <td>0.2712〔L3408〕</td>
      <td>0.4129〔L3408〕</td>
      <td>0.0530〔L3408〕</td>
      <td style="border-left: 2px solid #999;">0.8785〔L3408〕</td>
      <td>0.8215〔L3408〕</td>
      <td>0.9283〔L3408〕</td>
      <td>0.5658〔L3408〕</td>
      <td>0.7031〔L3408〕</td>
      <td>0.0544〔L3408〕</td>
      <td style="border-left: 2px solid #999;">0.8149〔L3408〕</td>
      <td>0.7657〔L3408〕</td>
      <td>0.9000〔L3408〕</td>
      <td><strong>0.6000</strong>〔L3408〕</td>
      <td><strong>0.7200</strong>〔L3408〕</td>
      <td>0.0571〔L3408〕</td>
    </tr>
    <tr><th scope="row">RCR 去变量图</th>
      <td style="border-left: 2px solid #999;"><strong>0.8181</strong>〔L3408〕</td>
      <td>0.7839〔L3408〕</td>
      <td><strong>0.8795</strong>〔L3408〕</td>
      <td><strong>0.3201</strong>〔L3408〕</td>
      <td><strong>0.4693</strong>〔L3408〕</td>
      <td>0.0549〔L3408〕</td>
      <td style="border-left: 2px solid #999;">0.8679〔L3408〕</td>
      <td>0.8092〔L3408〕</td>
      <td>0.9348〔L3408〕</td>
      <td>0.5115〔L3408〕</td>
      <td>0.6612〔L3408〕</td>
      <td><strong>0.0444</strong>〔L3408〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8337</strong>〔L3408〕</td>
      <td><strong>0.7800</strong>〔L3408〕</td>
      <td><strong>1.0000</strong>〔L3408〕</td>
      <td>0.4667〔L3408〕</td>
      <td>0.6364〔L3408〕</td>
      <td><strong>0.0000</strong>〔L3408〕</td>
    </tr>
    <tr><th scope="row">RCR 去校准（同权重）</th>
      <td style="border-left: 2px solid #999;">0.7680〔L3408〕</td>
      <td>0.6928〔L3408〕</td>
      <td>0.8726〔L3408〕</td>
      <td>0.2727〔L3408〕</td>
      <td>0.4155〔L3408〕</td>
      <td><strong>0.0498</strong>〔L3408〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8819</strong>〔L3408〕</td>
      <td><strong>0.8268</strong>〔L3408〕</td>
      <td><strong>0.9349</strong>〔L3408〕</td>
      <td><strong>0.5663</strong>〔L3408〕</td>
      <td><strong>0.7054</strong>〔L3408〕</td>
      <td>0.0491〔L3408〕</td>
      <td style="border-left: 2px solid #999;">0.8191〔L3408〕</td>
      <td>0.7695〔L3408〕</td>
      <td>0.8182〔L3408〕</td>
      <td><strong>0.6000</strong>〔L3408〕</td>
      <td>0.6923〔L3408〕</td>
      <td>0.1143〔L3408〕</td>
    </tr>
  </tbody>
</table>
