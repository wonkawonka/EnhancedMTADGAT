<!-- three-seed-summary-start -->
| 三种子统计（2026-11-15） | 规则 / 状态 |
|---|---|
| 正式模型选择（2026-11-22） | 用户确认继续采用原配置 RCR Scale；不采用自适应 RCR，不替换为联合调优配置。下列自适应结果仅保留为探索性对照，非最终模型。 |
| 统计种子 | 3407、42、2026；不含本地3408 |
| 统计方式 | 均值 ± 样本标准差（ddof=1）；只汇总3/3齐全单元 |
| 已核验 | 99/99项：3407为33/33，42为33/33，2026为33/33 |
| 最优加粗 | 各表各数据集指标的最高均值；FPR取最低；只在已齐全单元中比较，不代表显著优势 |
| 续跑 | [种子42六项续跑已完成](https://www.kaggle.com/code/daisychen2/battery-formal-seed42-resume-20261115)；2项恢复、4项首次运行，协议和累计轮数不变 |
| 原始结果 | [99项单种子指标CSV](/home/chenmj/projects/EnhancedMTADGAT/runs/kaggle_downloads/battery_multiseed_20261115/verified_results.csv)；本报告仅展示三种子汇总 |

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
      <td style="border-left: 2px solid #999;">0.8494 ± 0.0173〔K2/S42B/S2026B〕</td>
      <td>0.7902 ± 0.0253〔K2/S42B/S2026B〕</td>
      <td><strong>0.9202 ± 0.0046</strong>〔K2/S42B/S2026B〕</td>
      <td>0.4754 ± 0.0374〔K2/S42B/S2026B〕</td>
      <td>0.6263 ± 0.0311〔K2/S42B/S2026B〕</td>
      <td>0.0515 ± 0.0070〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8492 ± 0.0098</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7902 ± 0.0130</strong>〔K1/S42A/S2026A〕</td>
      <td>0.8814 ± 0.0591〔K1/S42A/S2026A〕</td>
      <td>0.6333 ± 0.0333〔K1/S42A/S2026A〕</td>
      <td>0.7354 ± 0.0050〔K1/S42A/S2026A〕</td>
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
    <tr><th scope="row">自适应 RCR（验证集可靠性）</th>
      <td style="border-left: 2px solid #999;">0.8378 ± 0.0072〔AVAL〕‡</td>
      <td>0.8116 ± 0.0163〔AVAL〕‡</td>
      <td>0.8936 ± 0.0095〔AVAL〕‡</td>
      <td>0.3236 ± 0.0328〔AVAL〕‡</td>
      <td>0.4744 ± 0.0344〔AVAL〕‡</td>
      <td>0.0484 ± 0.0079〔AVAL〕‡</td>
      <td style="border-left: 2px solid #999;"><strong>0.8500 ± 0.0210</strong>〔AVAL〕</td>
      <td><strong>0.7919 ± 0.0300</strong>〔AVAL〕</td>
      <td>0.9202 ± 0.0013〔AVAL〕</td>
      <td><strong>0.4827 ± 0.0522</strong>〔AVAL〕</td>
      <td><strong>0.6321 ± 0.0438</strong>〔AVAL〕</td>
      <td>0.0522 ± 0.0065〔AVAL〕</td>
      <td style="border-left: 2px solid #999;">0.8485 ± 0.0085〔AVAL〕</td>
      <td>0.7889 ± 0.0094〔AVAL〕</td>
      <td>0.8951 ± 0.0631〔AVAL〕</td>
      <td><strong>0.6444 ± 0.0192</strong>〔AVAL〕</td>
      <td><strong>0.7487 ± 0.0279</strong>〔AVAL〕</td>
      <td>0.0667 ± 0.0436〔AVAL〕</td>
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
      <td>0.8110 ± 0.0050〔K2/S42B/S2026B〕</td>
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
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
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
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">RCR 去整个校准</th>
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
      <td>0.8843 ± 0.0597〔K1/S42A/S2026A〕</td>
      <td><strong>0.6556 ± 0.0192</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7518 ± 0.0100</strong>〔K1/S42A/S2026A〕</td>
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">自适应 RCR（验证集可靠性）</th>
      <td style="border-left: 2px solid #999;">0.8378 ± 0.0072〔AVAL〕‡</td>
      <td><strong>0.8116 ± 0.0163</strong>〔AVAL〕‡</td>
      <td>0.8936 ± 0.0095〔AVAL〕‡</td>
      <td>0.3236 ± 0.0328〔AVAL〕‡</td>
      <td>0.4744 ± 0.0344〔AVAL〕‡</td>
      <td>0.0484 ± 0.0079〔AVAL〕‡</td>
      <td style="border-left: 2px solid #999;">0.8500 ± 0.0210〔AVAL〕</td>
      <td>0.7919 ± 0.0300〔AVAL〕</td>
      <td>0.9202 ± 0.0013〔AVAL〕</td>
      <td>0.4827 ± 0.0522〔AVAL〕</td>
      <td>0.6321 ± 0.0438〔AVAL〕</td>
      <td>0.0522 ± 0.0065〔AVAL〕</td>
      <td style="border-left: 2px solid #999;">0.8485 ± 0.0085〔AVAL〕</td>
      <td>0.7889 ± 0.0094〔AVAL〕</td>
      <td><strong>0.8951 ± 0.0631</strong>〔AVAL〕</td>
      <td>0.6444 ± 0.0192〔AVAL〕</td>
      <td>0.7487 ± 0.0279〔AVAL〕</td>
      <td><strong>0.0667 ± 0.0436</strong>〔AVAL〕</td>
    </tr>
  </tbody>
</table>

<!-- three-seed-summary-end -->

<!-- adaptive-ablation-table-start -->

<table>
  <caption>自适应 RCR 消融（三种子均值 ± 标准差）</caption>
  <thead>
    <tr><th rowspan="2">自适应RCR消融方法</th><th colspan="6">LFP</th><th colspan="6">NCM</th><th colspan="6">Brand1</th></tr>
    <tr><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th></tr>
  </thead>
  <tbody>
    <tr><th scope="row">自适应 RCR（完整）</th>
      <td style="border-left: 2px solid #999;"><strong>0.8378 ± 0.0072</strong>〔AVAL〕‡</td>
      <td><strong>0.8116 ± 0.0163</strong>〔AVAL〕‡</td>
      <td><strong>0.8936 ± 0.0095</strong>〔AVAL〕‡</td>
      <td><strong>0.3236 ± 0.0328</strong>〔AVAL〕‡</td>
      <td><strong>0.4744 ± 0.0344</strong>〔AVAL〕‡</td>
      <td><strong>0.0484 ± 0.0079</strong>〔AVAL〕‡</td>
      <td style="border-left: 2px solid #999;">0.8500 ± 0.0210〔AVAL〕</td>
      <td>0.7919 ± 0.0300〔AVAL〕</td>
      <td>0.9202 ± 0.0013〔AVAL〕</td>
      <td>0.4827 ± 0.0522〔AVAL〕</td>
      <td>0.6321 ± 0.0438〔AVAL〕</td>
      <td>0.0522 ± 0.0065〔AVAL〕</td>
      <td style="border-left: 2px solid #999;">0.8485 ± 0.0085〔AVAL〕</td>
      <td>0.7889 ± 0.0094〔AVAL〕</td>
      <td><strong>0.8951 ± 0.0631</strong>〔AVAL〕</td>
      <td>0.6444 ± 0.0192〔AVAL〕</td>
      <td>0.7487 ± 0.0279〔AVAL〕</td>
      <td><strong>0.0667 ± 0.0436</strong>〔AVAL〕</td>
    </tr>
    <tr><th scope="row">去变量图＋自适应校准</th>
      <td style="border-left: 2px solid #999;">0.8237 ± 0.0213〔AABL〕</td>
      <td>0.7927 ± 0.0261〔AABL〕</td>
      <td>0.8840 ± 0.0097〔AABL〕</td>
      <td>0.2987 ± 0.0291〔AABL〕</td>
      <td>0.4461 ± 0.0335〔AABL〕</td>
      <td>0.0488 ± 0.0007〔AABL〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8566 ± 0.0155</strong>〔AABL〕‡</td>
      <td><strong>0.7981 ± 0.0178</strong>〔AABL〕‡</td>
      <td>0.9155 ± 0.0061〔AABL〕‡</td>
      <td><strong>0.4958 ± 0.0488</strong>〔AABL〕‡</td>
      <td><strong>0.6424 ± 0.0420</strong>〔AABL〕‡</td>
      <td>0.0568 ± 0.0041〔AABL〕‡</td>
      <td style="border-left: 2px solid #999;">0.8219 ± 0.0254〔AABL〕</td>
      <td>0.7733 ± 0.0331〔AABL〕</td>
      <td>0.8025 ± 0.1711〔AABL〕</td>
      <td>0.5889 ± 0.0770〔AABL〕</td>
      <td>0.6667 ± 0.0000〔AABL〕</td>
      <td>0.1524 ± 0.1320〔AABL〕</td>
    </tr>
    <tr><th scope="row">去Transformer＋自适应校准</th>
      <td style="border-left: 2px solid #999;">0.8094 ± 0.0199〔AABL〕</td>
      <td>0.7797 ± 0.0443〔AABL〕</td>
      <td>0.8685 ± 0.0180〔AABL〕</td>
      <td>0.2871 ± 0.0543〔AABL〕</td>
      <td>0.4299 ± 0.0627〔AABL〕</td>
      <td>0.0538 ± 0.0079〔AABL〕</td>
      <td style="border-left: 2px solid #999;">0.7503 ± 0.0526〔AABL〕</td>
      <td>0.7047 ± 0.0363〔AABL〕</td>
      <td>0.8186 ± 0.0522〔AABL〕</td>
      <td>0.2129 ± 0.1306〔AABL〕</td>
      <td>0.3274 ± 0.1627〔AABL〕</td>
      <td><strong>0.0519 ± 0.0133</strong>〔AABL〕</td>
      <td style="border-left: 2px solid #999;">0.6257 ± 0.0986〔AABL〕</td>
      <td>0.5927 ± 0.0756〔AABL〕</td>
      <td>0.8141 ± 0.1636〔AABL〕</td>
      <td>0.2444 ± 0.1895〔AABL〕</td>
      <td>0.3350 ± 0.2398〔AABL〕</td>
      <td>0.0762 ± 0.0660〔AABL〕</td>
    </tr>
    <tr><th scope="row">去整个校准</th>
      <td style="border-left: 2px solid #999;">0.8279 ± 0.0266〔K2/S42B/S2026B〕</td>
      <td>0.7874 ± 0.0563〔K2/S42B/S2026B〕</td>
      <td>0.8914 ± 0.0117〔K2/S42B/S2026B〕</td>
      <td>0.3162 ± 0.0215〔K2/S42B/S2026B〕</td>
      <td>0.4665 ± 0.0226〔K2/S42B/S2026B〕</td>
      <td><strong>0.0484 ± 0.0076</strong>〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0217〔K2/S42B/S2026B〕</td>
      <td>0.7911 ± 0.0300〔K2/S42B/S2026B〕</td>
      <td><strong>0.9206 ± 0.0035</strong>〔K2/S42B/S2026B〕</td>
      <td>0.4894 ± 0.0507〔K2/S42B/S2026B〕</td>
      <td>0.6381 ± 0.0433〔K2/S42B/S2026B〕</td>
      <td>0.0524 ± 0.0033〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8512 ± 0.0080</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7921 ± 0.0093</strong>〔K1/S42A/S2026A〕</td>
      <td>0.8843 ± 0.0597〔K1/S42A/S2026A〕</td>
      <td><strong>0.6556 ± 0.0192</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7518 ± 0.0100</strong>〔K1/S42A/S2026A〕</td>
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
    </tr>
  </tbody>
</table>

| 自适应消融任务 | 记录 |
|---|---|
| AABL | `rcr_adaptive_ablation_20261122_v2`；18/18新增自适应评分完成；复用原正式去图/去Transformer训练权重 |
| 校准规则 | 去图、去Transformer各自计算α及P95；去整个校准直接用原始重构平方误差，均值与尺度校准均移除，独立计算正常验证P95 |
| 去整个校准来源 | 两种RCR共享同一完整骨干，复用正式R6_no_calibration的9组结果及原任务号；不是α全为1，也不保留尺度除法，无需重跑 |
| 尺度 | 保留各消融模型原有sigma(q)；LFP去图2026存在略高于0.05的尺度，按原值评分，未改为常数 |
| 比较边界 | 原数据、窗口、种子、模型选取规则不变；各结构参数量不同，不是容量匹配实验；验证集复用偏差仍保留 |
| AABL参考复现 | 15/18通过原0.1%分数误差及报警一致性检查；未通过：NCM_R4_no_graph_s3407, NCM_R4_no_graph_s42, NCM_R4_no_graph_s2026；‡单元保留数值复现限制，不表示正式核验通过 |
| 明细 | [36个报告单元（含正式去整个校准）](../../../runs/analysis/rcr_adaptive_ablation_20261122_v2/report_cells.csv)；[消融α](../../../runs/analysis/rcr_adaptive_ablation_20261122_v2/alphas.csv)；[四类工况](../../../runs/analysis/rcr_adaptive_ablation_20261122_v2/group_metrics.csv) |

<!-- adaptive-ablation-table-end -->


| 补充标记 | 说明 |
|---|---|
| AVAL | `rcr_adaptive_mean_20261122`；3407、42、2026；9组新评分完成；固定原权重，仅按正常验证可靠性确定7个均值修正强度 |
| 探索性 | 同一验证集同时确定α与P95；新增行作为探索性模型结果，不替换原RCR配置 |
| ‡ | LFP种子42、2026保留历史分数复现未通过标记；本轮公式、缓存、聚合和指标核验通过 |
| 明细 | [全部α与四类工况结果](../rcr_robustness/RCR_ADAPTIVE_MEAN_20261122.md) |

| 效率统计口径 | 说明 |
|---|---|
| 原模型/消融 | 保留原3407任务耗时(h)与峰值显存(MiB)；属于效率记录，非三种子均值 |
| AABL效率 | 本地RTX3060 Laptop；耗时为三种子重新推理及自适应评分的单元均值，显存为三种子峰值allocated最大值；不含原模型训练，不与端到端训练耗时混同 |
| 自适应RCR | 本地RTX3060 Laptop缓存后处理；耗时为三种子单元均值，显存为三种子峰值allocated最大值；包含首批复核及条件特征补算，不含已有骨干训练和残差缓存生成，不能作为端到端训练耗时比较 |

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
      <th scope="row">RCR 去整个校准</th>
      <td style="border-left: 2px solid #999;">0.007</td>
      <td>23.3</td>
      <td style="border-left: 2px solid #999;">0.002</td>
      <td>23.3</td>
      <td style="border-left: 2px solid #999;">0.005</td>
      <td>65.7</td>
    </tr>
    <tr><th scope="row">自适应 RCR（仅缓存后处理，AVAL）</th>
      <td style="border-left: 2px solid #999;">0.00533</td>
      <td>22.3</td>
      <td style="border-left: 2px solid #999;">0.00106</td>
      <td>22.3</td>
      <td style="border-left: 2px solid #999;">0.00158</td>
      <td>64.7</td>
    </tr>
    <tr><th scope="row">自适应去图（仅冻结模型评估，AABL）</th>
      <td style="border-left: 2px solid #999;">0.00915</td>
      <td>15.3</td>
      <td style="border-left: 2px solid #999;">0.00270</td>
      <td>15.3</td>
      <td style="border-left: 2px solid #999;">0.00299</td>
      <td>36.7</td>
    </tr>
    <tr><th scope="row">自适应去Transformer（仅冻结模型评估，AABL）</th>
      <td style="border-left: 2px solid #999;">0.00853</td>
      <td>22.3</td>
      <td style="border-left: 2px solid #999;">0.00224</td>
      <td>22.3</td>
      <td style="border-left: 2px solid #999;">0.00223</td>
      <td>64.6</td>
    </tr>
  </tbody>
</table>

<!-- raw-backbone-audit-start -->

| 无校准骨干核验 | 说明 |
|---|---|
| 任务 | RAW-AUDIT：三个数据集 × 三种子，18组新增前向评分，无重训；完整骨干及外部结果复用已核验正式产物 |
| 规则 | 所有RCR结构均完全关闭均值及尺度校准，分别计算正常验证P95；原窗口、对象、聚合规则不变；外部模型保留原评分 |
| 核验 | 新评分的校准参考与上一轮本地分数一致；复用结果逐项核对对象、标签和指标。历史NCM去图3项与Kaggle参考分数相对误差略超0.1%，报警判定一致；保留该限制 |
| 解释边界 | 同一已反复查看的测试集上的机制诊断；三种子不构成显著性证明；去Transformer仍保留嵌入、投影、位置编码和解码器 |
<table>
<thead><tr><th rowspan="2">无校准骨干与外部模型（三种子均值 ± 标准差）</th><th colspan="6">LFP</th><th colspan="6">NCM</th><th colspan="6">Brand1</th></tr><tr><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th></tr></thead>
<tbody>
<tr><th>完整骨干（无校准）</th><td>0.8279 ± 0.0266〔K2/S42B/S2026B〕</td><td>0.7874 ± 0.0563〔K2/S42B/S2026B〕</td><td>0.8914 ± 0.0117〔K2/S42B/S2026B〕</td><td>0.3162 ± 0.0215〔K2/S42B/S2026B〕</td><td>0.4665 ± 0.0226〔K2/S42B/S2026B〕</td><td>0.0484 ± 0.0076〔K2/S42B/S2026B〕</td><td>0.8492 ± 0.0217〔K2/S42B/S2026B〕</td><td>0.7911 ± 0.0300〔K2/S42B/S2026B〕</td><td>0.9206 ± 0.0035〔K2/S42B/S2026B〕</td><td>0.4894 ± 0.0507〔K2/S42B/S2026B〕</td><td>0.6381 ± 0.0433〔K2/S42B/S2026B〕</td><td>0.0524 ± 0.0033〔K2/S42B/S2026B〕</td><td>0.8512 ± 0.0080〔K1/S42A/S2026A〕</td><td>0.7921 ± 0.0093〔K1/S42A/S2026A〕</td><td>0.8843 ± 0.0597〔K1/S42A/S2026A〕</td><td>0.6556 ± 0.0192〔K1/S42A/S2026A〕</td><td>0.7518 ± 0.0100〔K1/S42A/S2026A〕</td><td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td></tr>
<tr><th>Anomaly_Transformer</th><td>0.7372 ± 0.0420〔K1/S42A/S2026A〕</td><td>0.6777 ± 0.0858〔K1/S42A/S2026A〕</td><td>0.8268 ± 0.0109〔K1/S42A/S2026A〕</td><td>0.2083 ± 0.0445〔K1/S42A/S2026A〕</td><td>0.3313 ± 0.0568〔K1/S42A/S2026A〕</td><td>0.0543 ± 0.0089〔K1/S42A/S2026A〕</td><td>0.7713 ± 0.0835〔K2/S2026B/S42C〕</td><td>0.7065 ± 0.0808〔K2/S2026B/S42C〕</td><td>0.8729 ± 0.0562〔K2/S2026B/S42C〕</td><td>0.3078 ± 0.1559〔K2/S2026B/S42C〕</td><td>0.4424 ± 0.1879〔K2/S2026B/S42C〕</td><td>0.0473 ± 0.0070〔K2/S2026B/S42C〕</td><td>0.8079 ± 0.0157〔K1/S42A/S2026A〕</td><td>0.7597 ± 0.0148〔K1/S42A/S2026A〕</td><td>0.8783 ± 0.1126〔K1/S42A/S2026A〕</td><td>0.5889 ± 0.1171〔K1/S42A/S2026A〕</td><td>0.6930 ± 0.0515〔K1/S42A/S2026A〕</td><td>0.0857 ± 0.0857〔K1/S42A/S2026A〕</td></tr>
<tr><th>DCdetector</th><td>0.5434 ± 0.0084〔K2/S42B/S2026B〕</td><td>0.5129 ± 0.0051〔K2/S42B/S2026B〕</td><td>0.4421 ± 0.0495〔K2/S42B/S2026B〕</td><td>0.0366 ± 0.0073〔K2/S42B/S2026B〕</td><td>0.0676 ± 0.0131〔K2/S42B/S2026B〕</td><td>0.0572 ± 0.0004〔K2/S42B/S2026B〕</td><td>0.6021 ± 0.0048〔S2026B/K3/S42C〕</td><td>0.5738 ± 0.0070〔S2026B/K3/S42C〕</td><td>0.5680 ± 0.0169〔S2026B/K3/S42C〕</td><td>0.0568 ± 0.0035〔S2026B/K3/S42C〕</td><td>0.1033 ± 0.0060〔S2026B/K3/S42C〕</td><td>0.0537 ± 0.0007〔S2026B/K3/S42C〕</td><td>0.4562 ± 0.0256〔K2/S42B/S2026B〕</td><td>0.4619 ± 0.0243〔K2/S42B/S2026B〕</td><td>0.2500 ± 0.2500〔K2/S42B/S2026B〕</td><td>0.0222 ± 0.0192〔K2/S42B/S2026B〕</td><td>0.0404 ± 0.0351〔K2/S42B/S2026B〕</td><td>0.0476 ± 0.0330〔K2/S42B/S2026B〕</td></tr>
<tr><th>DeepSVDD_MLP</th><td>0.8562 ± 0.0173〔K1/S42A/S2026A〕</td><td>0.8390 ± 0.0362〔K1/S42A/S2026A〕</td><td>0.8838 ± 0.0118〔K1/S42A/S2026A〕</td><td>0.4024 ± 0.0200〔K1/S42A/S2026A〕</td><td>0.5527 ± 0.0172〔K1/S42A/S2026A〕</td><td>0.0665 ± 0.0103〔K1/S42A/S2026A〕</td><td>0.6111 ± 0.0034〔K2/S2026B/S42C〕</td><td>0.5580 ± 0.0049〔K2/S2026B/S42C〕</td><td>0.6571 ± 0.0225〔K2/S2026B/S42C〕</td><td>0.0563 ± 0.0091〔K2/S2026B/S42C〕</td><td>0.1036 ± 0.0157〔K2/S2026B/S42C〕</td><td>0.0363 ± 0.0023〔K2/S2026B/S42C〕</td><td>0.8237 ± 0.0194〔K1/S42A/S2026A〕</td><td>0.7673 ± 0.0216〔K1/S42A/S2026A〕</td><td>0.8881 ± 0.0433〔K1/S42A/S2026A〕</td><td>0.5889 ± 0.0839〔K1/S42A/S2026A〕</td><td>0.7043 ± 0.0513〔K1/S42A/S2026A〕</td><td>0.0667 ± 0.0330〔K1/S42A/S2026A〕</td></tr>
<tr><th>IsolationForest</th><td>0.7142 ± 0.0079〔K1/S42A/S2026A〕</td><td>0.6521 ± 0.0101〔K1/S42A/S2026A〕</td><td>0.8238 ± 0.0042〔K1/S42A/S2026A〕</td><td>0.2092 ± 0.0115〔K1/S42A/S2026A〕</td><td>0.3335 ± 0.0151〔K1/S42A/S2026A〕</td><td>0.0559 ± 0.0016〔K1/S42A/S2026A〕</td><td>0.5569 ± 0.0081〔K2/S2026B/S42C〕</td><td>0.5186 ± 0.0070〔K2/S2026B/S42C〕</td><td>0.5041 ± 0.0446〔K2/S2026B/S42C〕</td><td>0.0275 ± 0.0016〔K2/S2026B/S42C〕</td><td>0.0522 ± 0.0032〔K2/S2026B/S42C〕</td><td>0.0338 ± 0.0040〔K2/S2026B/S42C〕</td><td>0.4858 ± 0.0168〔K2/S2026B/S42C〕</td><td>0.4479 ± 0.0155〔K2/S2026B/S42C〕</td><td>0.7778 ± 0.1925〔K2/S2026B/S42C〕</td><td>0.0556 ± 0.0192〔K2/S2026B/S42C〕</td><td>0.1023 ± 0.0327〔K2/S2026B/S42C〕</td><td>0.0190 ± 0.0165〔K2/S2026B/S42C〕</td></tr>
<tr><th>MTAD_GAT_ML4ITS</th><td>0.7278 ± 0.0063〔K1/S42A/S2026A〕</td><td>0.6422 ± 0.0140〔K1/S42A/S2026A〕</td><td>0.8413 ± 0.0018〔K1/S42A/S2026A〕</td><td>0.2342 ± 0.0099〔K1/S42A/S2026A〕</td><td>0.3663 ± 0.0121〔K1/S42A/S2026A〕</td><td>0.0553 ± 0.0024〔K1/S42A/S2026A〕</td><td>0.7635 ± 0.0123〔K1/S42A/S2026A〕</td><td>0.7208 ± 0.0105〔K1/S42A/S2026A〕</td><td>0.8628 ± 0.0234〔K1/S42A/S2026A〕</td><td>0.1955 ± 0.0251〔K1/S42A/S2026A〕</td><td>0.3184 ± 0.0341〔K1/S42A/S2026A〕</td><td>0.0385 ± 0.0058〔K1/S42A/S2026A〕</td><td>0.8210 ± 0.0147〔K2/S42B/S2026B〕</td><td>0.7638 ± 0.0107〔K2/S42B/S2026B〕</td><td>0.9028 ± 0.0293〔K2/S42B/S2026B〕</td><td>0.5111 ± 0.0770〔K2/S42B/S2026B〕</td><td>0.6503 ± 0.0607〔K2/S42B/S2026B〕</td><td>0.0476 ± 0.0165〔K2/S42B/S2026B〕</td></tr>
<tr><th>OmniAnomaly_release_port</th><td>0.7428 ± 0.0355〔K1/S42A/S2026A〕</td><td>0.6874 ± 0.0636〔K1/S42A/S2026A〕</td><td>0.8383 ± 0.0180〔K1/S42A/S2026A〕</td><td>0.2305 ± 0.0112〔K1/S42A/S2026A〕</td><td>0.3614 ± 0.0125〔K1/S42A/S2026A〕</td><td>0.0559 ± 0.0094〔K1/S42A/S2026A〕</td><td>0.5797 ± 0.0193〔K1/S42A/S2026A〕</td><td>0.5243 ± 0.0238〔K1/S42A/S2026A〕</td><td>0.6222 ± 0.0671〔K1/S42A/S2026A〕</td><td>0.0515 ± 0.0057〔K1/S42A/S2026A〕</td><td>0.0951 ± 0.0105〔K1/S42A/S2026A〕</td><td>0.0389 ± 0.0068〔K1/S42A/S2026A〕</td><td>0.4528 ± 0.0573〔K2/S42B/S2026B〕</td><td>0.4133 ± 0.0338〔K2/S42B/S2026B〕</td><td>0.4286 ± 0.5151〔K2/S42B/S2026B〕</td><td>0.0444 ± 0.0385〔K2/S42B/S2026B〕</td><td>0.0777 ± 0.0678〔K2/S42B/S2026B〕</td><td>0.0667 ± 0.0719〔K2/S42B/S2026B〕</td></tr>
<tr><th>TranAD_release</th><td>0.7765 ± 0.0119〔K1/S42A/S2026A〕</td><td>0.7169 ± 0.0241〔K1/S42A/S2026A〕</td><td>0.8483 ± 0.0064〔K1/S42A/S2026A〕</td><td>0.3224 ± 0.0045〔K1/S42A/S2026A〕</td><td>0.4672 ± 0.0057〔K1/S42A/S2026A〕</td><td>0.0721 ± 0.0025〔K1/S42A/S2026A〕</td><td>0.8295 ± 0.0032〔K1/S42A/S2026A〕</td><td>0.7658 ± 0.0025〔K1/S42A/S2026A〕</td><td>0.9171 ± 0.0041〔K1/S42A/S2026A〕</td><td>0.4418 ± 0.0027〔K1/S42A/S2026A〕</td><td>0.5964 ± 0.0018〔K1/S42A/S2026A〕</td><td>0.0497 ± 0.0029〔K1/S42A/S2026A〕</td><td>0.7791 ± 0.0108〔K2/S42B/S2026B〕</td><td>0.7340 ± 0.0083〔K2/S42B/S2026B〕</td><td>0.8722 ± 0.0048〔K2/S42B/S2026B〕</td><td>0.4556 ± 0.0192〔K2/S42B/S2026B〕</td><td>0.5984 ± 0.0179〔K2/S42B/S2026B〕</td><td>0.0571 ± 0.0000〔K2/S42B/S2026B〕</td></tr>
</tbody></table>
<table>
<thead><tr><th rowspan="2">统一关闭校准的结构贡献（三种子均值 ± 标准差）</th><th colspan="6">LFP</th><th colspan="6">NCM</th><th colspan="6">Brand1</th></tr><tr><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th><th>AP</th><th>AUROC</th><th>P</th><th>R</th><th>F1</th><th>FPR</th></tr></thead>
<tbody>
<tr><th>完整骨干（无校准）</th><td>0.8279 ± 0.0266〔K2/S42B/S2026B〕</td><td>0.7874 ± 0.0563〔K2/S42B/S2026B〕</td><td>0.8914 ± 0.0117〔K2/S42B/S2026B〕</td><td>0.3162 ± 0.0215〔K2/S42B/S2026B〕</td><td>0.4665 ± 0.0226〔K2/S42B/S2026B〕</td><td>0.0484 ± 0.0076〔K2/S42B/S2026B〕</td><td>0.8492 ± 0.0217〔K2/S42B/S2026B〕</td><td>0.7911 ± 0.0300〔K2/S42B/S2026B〕</td><td>0.9206 ± 0.0035〔K2/S42B/S2026B〕</td><td>0.4894 ± 0.0507〔K2/S42B/S2026B〕</td><td>0.6381 ± 0.0433〔K2/S42B/S2026B〕</td><td>0.0524 ± 0.0033〔K2/S42B/S2026B〕</td><td>0.8512 ± 0.0080〔K1/S42A/S2026A〕</td><td>0.7921 ± 0.0093〔K1/S42A/S2026A〕</td><td>0.8843 ± 0.0597〔K1/S42A/S2026A〕</td><td>0.6556 ± 0.0192〔K1/S42A/S2026A〕</td><td>0.7518 ± 0.0100〔K1/S42A/S2026A〕</td><td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td></tr>
<tr><th>去变量图（无校准）</th><td>0.7950 ± 0.0314〔RAW-AUDIT〕</td><td>0.7361 ± 0.0650〔RAW-AUDIT〕</td><td>0.8784 ± 0.0058〔RAW-AUDIT〕</td><td>0.2942 ± 0.0223〔RAW-AUDIT〕</td><td>0.4405 ± 0.0253〔RAW-AUDIT〕</td><td>0.0509 ± 0.0032〔RAW-AUDIT〕</td><td>0.8523 ± 0.0197〔RAW-AUDIT〕</td><td>0.7885 ± 0.0213〔RAW-AUDIT〕</td><td>0.9151 ± 0.0111〔RAW-AUDIT〕</td><td>0.4864 ± 0.0608〔RAW-AUDIT〕</td><td>0.6339 ± 0.0549〔RAW-AUDIT〕</td><td>0.0557 ± 0.0058〔RAW-AUDIT〕</td><td>0.8247 ± 0.0301〔RAW-AUDIT〕</td><td>0.7756 ± 0.0374〔RAW-AUDIT〕</td><td>0.7987 ± 0.1744〔RAW-AUDIT〕</td><td>0.5778 ± 0.0694〔RAW-AUDIT〕</td><td>0.6587 ± 0.0137〔RAW-AUDIT〕</td><td>0.1524 ± 0.1320〔RAW-AUDIT〕</td></tr>
<tr><th>去 Transformer（无校准）</th><td>0.7894 ± 0.0427〔RAW-AUDIT〕</td><td>0.7473 ± 0.0725〔RAW-AUDIT〕</td><td>0.8608 ± 0.0195〔RAW-AUDIT〕</td><td>0.2559 ± 0.0053〔RAW-AUDIT〕</td><td>0.3944 ± 0.0066〔RAW-AUDIT〕</td><td>0.0519 ± 0.0086〔RAW-AUDIT〕</td><td>0.7460 ± 0.0517〔RAW-AUDIT〕</td><td>0.6977 ± 0.0350〔RAW-AUDIT〕</td><td>0.8274 ± 0.0459〔RAW-AUDIT〕</td><td>0.2291 ± 0.1255〔RAW-AUDIT〕</td><td>0.3490 ± 0.1579〔RAW-AUDIT〕</td><td>0.0533 ± 0.0132〔RAW-AUDIT〕</td><td>0.6098 ± 0.1002〔RAW-AUDIT〕</td><td>0.5768 ± 0.0748〔RAW-AUDIT〕</td><td>0.7778 ± 0.2097〔RAW-AUDIT〕</td><td>0.2222 ± 0.1836〔RAW-AUDIT〕</td><td>0.3065 ± 0.2298〔RAW-AUDIT〕</td><td>0.0857 ± 0.0756〔RAW-AUDIT〕</td></tr>
</tbody></table>

| 本地评分效率（18组） | 数值 |
|---|---:|
| 累计单元耗时 | 346.0 秒 |
| 峰值显存 allocated / reserved | 64.6 / 80.0 MiB |
| 硬件 | RTX 3060 Laptop，FP32，batch 128 |

## 单种子候选模型补充记录（3407；探索性，不替换正式主结果）

本节按用户要求记录两个后续候选：新版互补遮蔽 Masked-C3，以及 A0 加 C3-FiLM（A3）。另保留 A3 加中心化乘性 FiLM 作为 FiLM 形式消融。三者均为 seed=3407 的单种子结果；没有跨种子稳定性证据，不据此更新正式主模型。

### 候选模型对比

| 候选模型 | LFP AP / AUROC / F1 / FPR | NCM AP / AUROC / F1 / FPR | Brand1 AP / AUROC / F1 / FPR | 任务与评分口径 |
|---|---|---|---|---|
| **A0 + C3-FiLM（A3）** | 0.7184 / 0.5780 / 0.4142 / 0.0404 | 0.8570 / 0.7919 / 0.6637 / 0.0650 | 0.8450 / 0.7924 / 0.7143 / 0.1714 | `C3-1124-3407-v1`；七通道全变量 Raw-MSE，正常验证 P95；复用正式 A0 对照 |
| **新版互补遮蔽 Masked-C3** | 0.7928 / 0.7961 / 0.2852 / 0.0492 | 0.9012 / 0.8529 / 0.7563 / 0.0564 | 0.7957 / 0.7190 / 0.6102 / 0.3143 | `rcr_masked_normalized_compare_20261125_s3407_v1`；五响应通道归一化 masked-MAE，片段/车辆 Top-5%，各自正常验证 P95 |

参照 A0（完整 RCR 骨干、全变量 Raw-MSE、正常验证 P95）：LFP `0.7973 / 0.7225 / 0.4920 / 0.0555`，NCM `0.8732 / 0.8242 / 0.6874 / 0.0557`，Brand1 `0.8446 / 0.7819 / 0.7407 / 0.1143`（每格依次为 AP / AUROC / F1 / FPR；任务 `K1/K2`，seed 3407）。

**跨模型数值不能当成完全同评分器的严格比较**：A3 与 A0 同为七通道 Raw-MSE；Masked-C3 改为五响应通道归一化 masked-MAE。新版 Masked-C3 与旧版整通道遮蔽之间才是本轮相同评分口径下的直接比较。正式主表中的原模型数值与选择不因本节改变。

### 候选机制消融记录

| 机制/版本 | LFP AP / F1 | NCM AP / F1 | Brand1 AP / F1 | 评分范围及该对照改变的内容 |
|---|---:|---:|---:|---|
| A0：完整骨干，无 C3-FiLM | 0.7973 / 0.4920 | 0.8732 / 0.6874 | 0.8446 / 0.7407 | 七通道 Raw-MSE；基线 |
| A0 + C3-FiLM（A3） | 0.7184 / 0.4142 | 0.8570 / 0.6637 | 0.8450 / 0.7143 | 七通道 Raw-MSE；新增 C3 工况编码与 FiLM |
| A3 + 中心化乘性 FiLM | 0.8252 / 0.4920 | 0.8307 / 0.5989 | 0.8209 / 0.6909 | 七通道 Raw-MSE；相对 A3 删除偏移分支并中心化乘性调制 |
| 旧版整通道遮蔽 | 0.8776 / 0.4496 | 0.8859 / 0.6954 | 0.7853 / 0.6429 | 五响应通道归一化 masked-MAE；与下一行评分一致 |
| 新版互补遮蔽 Masked-C3 | 0.7928 / 0.2852 | 0.9012 / 0.7563 | 0.7957 / 0.6102 | 五响应通道归一化 masked-MAE；相对旧版改为互补遮蔽与预测融合 |

结果解读：A3 未在三个数据集上稳定超过 A0；中心化 FiLM 仅在 LFP 提高 AP，F1 与 A0 持平，在 NCM、Brand1 退步。新版互补遮蔽相对旧版遮蔽只在 NCM 同时提高 AP/F1，LFP 明显下降，Brand1 AP 略升但 F1 下降。**目前两条候选路线都没有跨数据集的稳定增益，因此记录为后续正式候选，不宣布为下一个正式模型，也不替换当前 RCR Scale/A0。**

### 可复核产物与保留规则

- Masked-C3 对照报告、逐样本分数、阈值、耗时/显存及校验记录：[`rcr_masked_normalized_compare_20261125_s3407_v1`](../../../runs/internal/rcr_masked_normalized_compare_20261125_s3407_v1/REPORT.md)。
- A3 训练结果、指标、权重及有效配置：[`rcr_c3_a3_20261124_s3407_v1`](../../../runs/internal/rcr_c3_a3_20261124_s3407_v1/metrics.csv)。任务号分别为 `C3-1124-3407-v1-LFP-A3`、`...-NCM-A3`、`...-Brand1-A3`。
- 中心化 FiLM 完整三数据集单种子结果、权重、阈值与逐对象诊断：[`rcr_centered_c3_formal_20261124_s3407_v1`](../../../runs/internal/rcr_centered_c3_formal_20261124_s3407_v1/comparison.csv)。
- 三组目录及对应 configs、源码、`complete.json`、`protocol_manifest.json`、样本映射均保留；它们是本节结论的可追溯证据，不作为临时文件清理。

清理状态：用户要求删除的 `runs/internal/rcr_mechanism_checks_20261124_s3407_v1`（原约 38 MiB，图后 ReLU/协方差评分/压差特征诊断）结果目录已清除；其独立配置与 runner/source 文件尚在仓库外置路径，待代码清理审查。C3 快筛调参配置、参数结果和核验记录明确保留：`configs/internal/rcr_c3_a3_quick_search_20261124.json`、`runs/internal/rcr_c3_a3_quick_search_20261124/` 与 `src/runners/run_rcr_c3_quick_search.py`。后续可清理快筛目录中的 `sample_windows.npz` 和重复屏幕日志，但应保留 `result.json`、`plan_snapshot.json`、`complete.json` 及关键首批核验记录。不要清理 `rcr_masked_channels_20261124`（约 47 MiB）：它是新版对照里的旧遮蔽结果来源；也保留 `rcr_masked_c3_all_20261124_s3407_v1`（约 54 MiB）、本节三个候选目录（约 118/25/7.5 MiB）及其 configs/manifest/映射。


## 图内 FiLM、工况驱动动态图与 Graph-C3-CVAE（2026-11-28）

图实验 18/18 项和 NCM CVAE 3/3 项均完成。种子为 3407、42、2026，使用正式冻结划分。图实验与 A0 均为七变量 Raw-MSE。CVAE 用五个响应变量的 Gaussian NLL 加条件 KL，同时保留 A0 的五变量与七变量分数供比较。五变量分数排除电流、SOC 的残差。CVAE 仍用这两路信号作为工况。分数取窗口 Top-5% 后聚合到片段，Brand1 再聚合到车辆。F1、召回和 FPR 使用各模型正常验证集的全局 P95。固定测试 FPR 的召回仅作事后诊断。

### 图实验（三种子均值 ± 样本标准差）

各格为 **AP / F1**。

| 模型 | LFP | NCM | Brand1 |
| --- | --- | --- | --- |
| A0 | 0.8279 ± 0.0266 / 0.4665 ± 0.0226 | 0.8492 ± 0.0217 / 0.6381 ± 0.0433 | 0.8512 ± 0.0080 / 0.7518 ± 0.0100 |
| 图内 FiLM | 0.8099 ± 0.0326 / 0.4825 ± 0.0099 | 0.8415 ± 0.0093 / 0.6040 ± 0.0545 | 0.8389 ± 0.0112 / 0.7276 ± 0.0430 |
| 工况驱动动态图 | 0.7939 ± 0.0506 / 0.5041 ± 0.0927 | 0.8405 ± 0.0187 / 0.6162 ± 0.0467 | 0.8468 ± 0.0097 / 0.7516 ± 0.0194 |

逐种子明细各格为 **AP / AUROC / F1 / FPR**。

| 模型 | 种子 | LFP | NCM | Brand1 |
| --- | --- | --- | --- | --- |
| A0 | 3407 | 0.7973 / 0.7225 / 0.4920 / 0.0555 | 0.8732 / 0.8242 / 0.6874 / 0.0557 | 0.8446 / 0.7819 / 0.7407 / 0.1143 |
| A0 | 42 | 0.8454 / 0.8220 / 0.4584 / 0.0404 | 0.8437 / 0.7836 / 0.6064 / 0.0491 | 0.8489 / 0.7943 / 0.7600 / 0.0286 |
| A0 | 2026 | 0.8412 / 0.8178 / 0.4490 / 0.0492 | 0.8308 / 0.7656 / 0.6206 / 0.0524 | 0.8600 / 0.8000 / 0.7547 / 0.0857 |
| 图内 FiLM | 3407 | 0.7766 / 0.6866 / 0.4803 / 0.0498 | 0.8476 / 0.7799 / 0.6352 / 0.0577 | 0.8268 / 0.7714 / 0.6780 / 0.2571 |
| 图内 FiLM | 42 | 0.8115 / 0.7741 / 0.4739 / 0.0467 | 0.8460 / 0.7739 / 0.6358 / 0.0458 | 0.8490 / 0.7933 / 0.7547 / 0.0857 |
| 图内 FiLM | 2026 | 0.8417 / 0.8151 / 0.4933 / 0.0625 | 0.8308 / 0.7656 / 0.5411 / 0.0444 | 0.8410 / 0.7848 / 0.7500 / 0.0000 |
| 工况驱动动态图 | 3407 | 0.8435 / 0.8112 / 0.6084 / 0.0744 | 0.8532 / 0.7927 / 0.6337 / 0.0577 | 0.8407 / 0.7886 / 0.7547 / 0.0857 |
| 工况驱动动态图 | 42 | 0.7960 / 0.7234 / 0.4727 / 0.0448 | 0.8493 / 0.7836 / 0.6517 / 0.0517 | 0.8580 / 0.8038 / 0.7692 / 0.0571 |
| 工况驱动动态图 | 2026 | 0.7423 / 0.6272 / 0.4311 / 0.0549 | 0.8191 / 0.7430 / 0.5633 / 0.0424 | 0.8418 / 0.7914 / 0.7308 / 0.0857 |

NCM 的同误报预算诊断，各格为 **高内阻召回 / 低容量召回**，正常测试 FPR ≤ 5%。

| 模型 | 3407 | 42 | 2026 |
| --- | --- | --- | --- |
| A0 | 73.1% / 66.2% | 62.5% / 63.8% | 68.2% / 56.6% |
| 图内 FiLM | 56.0% / 66.7% | 64.1% / 72.3% | 33.3% / 78.1% |
| 工况驱动动态图 | 58.2% / 70.6% | 68.2% / 70.8% | 65.3% / 52.5% |

图内 FiLM 相对 A0 的三种子平均 AP 差值（LFP、NCM、Brand1）为 -0.0180、-0.0077、-0.0122。

工况驱动动态图相对 A0 的三种子平均 AP 差值（LFP、NCM、Brand1）为 -0.0340、-0.0087、-0.0043。

LFP 的两种新图机制提高了三种子平均 F1，但平均 AP 下降。以 seed 3407 动态图为例，AP 从 0.7973 升至 0.8435，F1 从 0.4920 升至 0.6084，测试 FPR 从 5.55% 升至 7.44%。该 AP 收益在另两个种子上没有复现。NCM 两种图机制在 seed 42 改善了高内阻召回，三种子平均仍低于 A0。

### NCM Graph-C3-CVAE 与 A0 双口径

固定误报预算列使用相同的 1,508 个正常测试片段，并分别统计 579 个高内阻和 585 个低容量片段。

| 模型和评分 | 种子 | AP | AUROC | Precision | Recall | F1 | FPR | 高内阻召回 @ 5% FPR | 低容量召回 @ 5% FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 七变量 Raw-MSE | 3407 | 0.8732 | 0.8242 | 0.9244 | 0.5471 | 0.6874 | 0.0557 | 73.1% | 66.2% |
| A0 七变量 Raw-MSE | 42 | 0.8437 | 0.7836 | 0.9198 | 0.4523 | 0.6064 | 0.0491 | 62.5% | 63.8% |
| A0 七变量 Raw-MSE | 2026 | 0.8308 | 0.7656 | 0.9176 | 0.4688 | 0.6206 | 0.0524 | 68.2% | 56.6% |
| A0 七变量 Raw-MSE | 均值 | 0.8492 | 0.7911 | 0.9206 | 0.4894 | 0.6381 | 0.0524 | 67.9% | 62.2% |
| A0 五变量 Raw-MSE | 3407 | 0.8685 | 0.8149 | 0.9191 | 0.5205 | 0.6646 | 0.0570 | 66.7% | 68.9% |
| A0 五变量 Raw-MSE | 42 | 0.8405 | 0.7760 | 0.9159 | 0.4523 | 0.6056 | 0.0517 | 61.5% | 64.6% |
| A0 五变量 Raw-MSE | 2026 | 0.8375 | 0.7784 | 0.9206 | 0.4076 | 0.5650 | 0.0438 | 67.9% | 47.4% |
| A0 五变量 Raw-MSE | 均值 | 0.8488 | 0.7898 | 0.9185 | 0.4601 | 0.6117 | 0.0508 | 65.3% | 60.3% |
| Graph-C3-CVAE 五响应 NLL + KL | 3407 | 0.7158 | 0.6420 | 0.8587 | 0.2072 | 0.3339 | 0.0424 | 18.5% | 36.6% |
| Graph-C3-CVAE 五响应 NLL + KL | 42 | 0.7052 | 0.6282 | 0.8462 | 0.1641 | 0.2749 | 0.0371 | 13.0% | 32.6% |
| Graph-C3-CVAE 五响应 NLL + KL | 2026 | 0.7256 | 0.6517 | 0.8672 | 0.2227 | 0.3544 | 0.0424 | 21.1% | 39.1% |
| Graph-C3-CVAE 五响应 NLL + KL | 均值 | 0.7156 | 0.6406 | 0.8574 | 0.1980 | 0.3211 | 0.0407 | 17.5% | 36.1% |

CVAE 评分分量诊断，各分量独立做窗口 Top-5% 聚合。

| 评分 | 3407 AP | 42 AP | 2026 AP | 平均 AP |
| --- | --- | --- | --- | --- |
| NLL + KL | 0.7158 | 0.7052 | 0.7256 | 0.7156 |
| NLL | 0.6561 | 0.6538 | 0.6730 | 0.6609 |
| KL | 0.8198 | 0.8189 | 0.8167 | 0.8185 |

CVAE 对比同为五响应通道的 A0，三种子平均 AP 从 0.8488 降到 0.7156，固定误报预算下的高内阻召回从 65.3% 降到 17.5%。

单独使用 KL 的三个种子 AP 均高于当前总分，说明当前分数组合损失了一部分排序信息。KL 单项仍低于 A0 五变量 AP，属于事后诊断，未用于选模。历史提到的 42 个漏检片段尚缺可核验的原始 ID 清单，本节按全部高内阻片段统计。

### 任务与核验来源

- A0 七变量为正式 R6 去校准结果。五变量 A0 的 3407 来自中心化 FiLM 对照，42、2026 来自相同正式 A0 权重的双口径重评分。七变量重评分与正式 AP 的差异小于 0.00001。本节以正式七变量结果为准。[A0 正式索引](../../../runs/kaggle_downloads/battery_multiseed_20261115/verified_results.csv) · [五变量 3407](../../../runs/internal/rcr_centered_c3_formal_20261124_s3407_v1/comparison.csv) · [五变量 42、2026](../../../runs/internal/ncm_a0_dual_score_20261127/comparison.csv)
- 图实验的 3407 任务号前缀为 `rcr_conditioned_graph_formal_20261127_v2`。Kaggle 42、2026 的脚本版本 ID 分别是 `374639246`、`374639484`，各核验 6 个单元。[本地结果](../../../runs/internal/rcr_conditioned_graph_formal_20261127_v2_s3407/metrics.json) · [Kaggle 42](../../../runs/kaggle_downloads/rcr_graph_condition_20261127/daisychen2/v1_sv374639246/verified_metrics.json) · [Kaggle 2026](../../../runs/kaggle_downloads/rcr_graph_condition_20261127/chenmjdaisy/v1_sv374639484/verified_metrics.json)
- CVAE 任务号为 `graph_c3_cvae_ncm_20261127_s{3407,42,2026}_v1`。Kaggle 脚本版本 ID 分别为 `374666461`、`374666464`。[3407](../../../runs/internal/graph_c3_cvae_ncm_20261127_s3407_v1/metrics.json) · [42](../../../runs/kaggle_downloads/graph_c3_cvae_20261127/daisychen2/v1_sv374666461/verified_metrics.json) · [2026](../../../runs/kaggle_downloads/graph_c3_cvae_20261127/chenmjdaisy/v1_sv374666464/verified_metrics.json)

## 主要候选：A0 + 四维电流条件 P95（J3，2026-11-30）

四维 J3 为当前主要候选。它冻结完整 A0 骨干，以七变量全窗重构 MSE 为原始误差，在每个数据集和种子的 20,000 个正常训练窗上，用电流均值、标准差、极差和平均绝对相邻差拟合线性 log-P95 参照。评分后按 Top 5% 聚合到片段，Brand1 再按车辆内 Top 5% 片段聚合。八维 J4 保留为工况输入消融。

两表均为 seed 3407、42、2026 的均值 ± 样本标准差。LFP/NCM 按片段计算，Brand1 按车辆计算。外部模型复用已核验的原生评分，P、R、F1 和 FPR 采用各方法自己的正常验证 P95。R@5% 为测试集 FPR 不超过 5% 时的最大故障召回率。每个模型和种子按测试正常对象数向下取整确定误报预算，同分对象使用相同判定。LFP、NCM、Brand1 的误报预算分别为 79 个片段、75 个片段和 1 辆车。每格括号为任务号。加粗表示该表同数据集、同指标的最佳均值，FPR 取低。

### 主要候选对比表

<table>
  <thead>
    <tr><th rowspan="2">对比模型</th><th colspan="7">LFP</th><th colspan="7">NCM</th><th colspan="7">Brand1</th></tr>
    <tr><th style="border-left: 2px solid #999;">AP</th><th>AUROC</th><th>P</th><th>R</th><th>R@5%</th><th>F1</th><th>FPR</th><th style="border-left: 2px solid #999;">AP</th><th>AUROC</th><th>P</th><th>R</th><th>R@5%</th><th>F1</th><th>FPR</th><th style="border-left: 2px solid #999;">AP</th><th>AUROC</th><th>P</th><th>R</th><th>R@5%</th><th>F1</th><th>FPR</th></tr>
  </thead>
  <tbody>
    <tr><th scope="row">A0 + 四维条件 P95（J3，主要候选）</th>
      <td style="border-left: 2px solid #999;">0.8465 ± 0.0350〔rcr-j3-validation-v1〕</td>
      <td>0.8030 ± 0.0718〔rcr-j3-validation-v1〕</td>
      <td><strong>0.9039 ± 0.0185</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.3597 ± 0.0179〔rcr-j3-validation-v1〕</td>
      <td><strong>0.3713 ± 0.0432</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.5145 ± 0.0207〔rcr-j3-validation-v1〕</td>
      <td>0.0477 ± 0.0084〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8555 ± 0.0213</strong>〔rcr-j3-validation-v1〕</td>
      <td><strong>0.7988 ± 0.0294</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.9171 ± 0.0051〔rcr-j3-validation-v1〕</td>
      <td><strong>0.5120 ± 0.0454</strong>〔rcr-j3-validation-v1〕</td>
      <td><strong>0.4907 ± 0.0440</strong>〔rcr-j3-validation-v1〕</td>
      <td><strong>0.6564 ± 0.0378</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.0575 ± 0.0034〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8482 ± 0.0128〔rcr-j3-validation-v1〕</td>
      <td>0.7787 ± 0.0305〔rcr-j3-validation-v1〕</td>
      <td>0.8653 ± 0.0758〔rcr-j3-validation-v1〕</td>
      <td><strong>0.6778 ± 0.0192</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.6333 ± 0.0000〔rcr-j3-validation-v1〕</td>
      <td><strong>0.7584 ± 0.0187</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.0952 ± 0.0660〔rcr-j3-validation-v1〕</td>
    </tr>
    <tr><th scope="row">A0 Raw-MSE</th>
      <td style="border-left: 2px solid #999;">0.8279 ± 0.0266〔K2/S42B/S2026B〕</td>
      <td>0.7874 ± 0.0563〔K2/S42B/S2026B〕</td>
      <td>0.8914 ± 0.0117〔K2/S42B/S2026B〕</td>
      <td>0.3162 ± 0.0215〔K2/S42B/S2026B〕</td>
      <td>0.3244 ± 0.0182〔K2/S42B/S2026B〕</td>
      <td>0.4665 ± 0.0226〔K2/S42B/S2026B〕</td>
      <td>0.0484 ± 0.0076〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0217〔K2/S42B/S2026B〕</td>
      <td>0.7911 ± 0.0300〔K2/S42B/S2026B〕</td>
      <td><strong>0.9206 ± 0.0035</strong>〔K2/S42B/S2026B〕</td>
      <td>0.4894 ± 0.0507〔K2/S42B/S2026B〕</td>
      <td>0.4797 ± 0.0385〔K2/S42B/S2026B〕</td>
      <td>0.6381 ± 0.0433〔K2/S42B/S2026B〕</td>
      <td>0.0524 ± 0.0033〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8512 ± 0.0080</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7921 ± 0.0093</strong>〔K1/S42A/S2026A〕</td>
      <td>0.8843 ± 0.0597〔K1/S42A/S2026A〕</td>
      <td>0.6556 ± 0.0192〔K1/S42A/S2026A〕</td>
      <td><strong>0.6444 ± 0.0192</strong>〔K1/S42A/S2026A〕</td>
      <td>0.7518 ± 0.0100〔K1/S42A/S2026A〕</td>
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">RCR-Scale</th>
      <td style="border-left: 2px solid #999;">0.8379 ± 0.0071〔K2/S42B/S2026B〕</td>
      <td>0.8110 ± 0.0050〔K2/S42B/S2026B〕</td>
      <td>0.8954 ± 0.0076〔K2/S42B/S2026B〕</td>
      <td>0.3293 ± 0.0293〔K2/S42B/S2026B〕</td>
      <td>0.3360 ± 0.0222〔K2/S42B/S2026B〕</td>
      <td>0.4810 ± 0.0310〔K2/S42B/S2026B〕</td>
      <td>0.0482 ± 0.0057〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8494 ± 0.0173〔K2/S42B/S2026B〕</td>
      <td>0.7902 ± 0.0253〔K2/S42B/S2026B〕</td>
      <td>0.9202 ± 0.0046〔K2/S42B/S2026B〕</td>
      <td>0.4754 ± 0.0374〔K2/S42B/S2026B〕</td>
      <td>0.4738 ± 0.0249〔K2/S42B/S2026B〕</td>
      <td>0.6263 ± 0.0311〔K2/S42B/S2026B〕</td>
      <td>0.0515 ± 0.0070〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0098〔K1/S42A/S2026A〕</td>
      <td>0.7902 ± 0.0130〔K1/S42A/S2026A〕</td>
      <td>0.8814 ± 0.0591〔K1/S42A/S2026A〕</td>
      <td>0.6333 ± 0.0333〔K1/S42A/S2026A〕</td>
      <td>0.6333 ± 0.0333〔K1/S42A/S2026A〕</td>
      <td>0.7354 ± 0.0050〔K1/S42A/S2026A〕</td>
      <td>0.0762 ± 0.0436〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">MTAD-GAT（ML4ITS）</th>
      <td style="border-left: 2px solid #999;">0.7278 ± 0.0063〔K1/S42A/S2026A〕</td>
      <td>0.6422 ± 0.0140〔K1/S42A/S2026A〕</td>
      <td>0.8413 ± 0.0018〔K1/S42A/S2026A〕</td>
      <td>0.2342 ± 0.0099〔K1/S42A/S2026A〕</td>
      <td>0.2174 ± 0.0073〔K1/S42A/S2026A〕</td>
      <td>0.3663 ± 0.0121〔K1/S42A/S2026A〕</td>
      <td>0.0553 ± 0.0024〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7635 ± 0.0123〔K1/S42A/S2026A〕</td>
      <td>0.7208 ± 0.0105〔K1/S42A/S2026A〕</td>
      <td>0.8628 ± 0.0234〔K1/S42A/S2026A〕</td>
      <td>0.1955 ± 0.0251〔K1/S42A/S2026A〕</td>
      <td>0.2312 ± 0.0324〔K1/S42A/S2026A〕</td>
      <td>0.3184 ± 0.0341〔K1/S42A/S2026A〕</td>
      <td>0.0385 ± 0.0058〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.8210 ± 0.0147〔K2/S42B/S2026B〕</td>
      <td>0.7638 ± 0.0107〔K2/S42B/S2026B〕</td>
      <td><strong>0.9028 ± 0.0293</strong>〔K2/S42B/S2026B〕</td>
      <td>0.5111 ± 0.0770〔K2/S42B/S2026B〕</td>
      <td>0.4778 ± 0.0509〔K2/S42B/S2026B〕</td>
      <td>0.6503 ± 0.0607〔K2/S42B/S2026B〕</td>
      <td>0.0476 ± 0.0165〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">TranAD</th>
      <td style="border-left: 2px solid #999;">0.7765 ± 0.0119〔K1/S42A/S2026A〕</td>
      <td>0.7169 ± 0.0241〔K1/S42A/S2026A〕</td>
      <td>0.8483 ± 0.0064〔K1/S42A/S2026A〕</td>
      <td>0.3224 ± 0.0045〔K1/S42A/S2026A〕</td>
      <td>0.2656 ± 0.0118〔K1/S42A/S2026A〕</td>
      <td>0.4672 ± 0.0057〔K1/S42A/S2026A〕</td>
      <td>0.0721 ± 0.0025〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.8295 ± 0.0032〔K1/S42A/S2026A〕</td>
      <td>0.7658 ± 0.0025〔K1/S42A/S2026A〕</td>
      <td>0.9171 ± 0.0041〔K1/S42A/S2026A〕</td>
      <td>0.4418 ± 0.0027〔K1/S42A/S2026A〕</td>
      <td>0.4408 ± 0.0029〔K1/S42A/S2026A〕</td>
      <td>0.5964 ± 0.0018〔K1/S42A/S2026A〕</td>
      <td>0.0497 ± 0.0029〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7791 ± 0.0108〔K2/S42B/S2026B〕</td>
      <td>0.7340 ± 0.0083〔K2/S42B/S2026B〕</td>
      <td>0.8722 ± 0.0048〔K2/S42B/S2026B〕</td>
      <td>0.4556 ± 0.0192〔K2/S42B/S2026B〕</td>
      <td>0.3778 ± 0.0192〔K2/S42B/S2026B〕</td>
      <td>0.5984 ± 0.0179〔K2/S42B/S2026B〕</td>
      <td>0.0571 ± 0.0000〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">Anomaly Transformer</th>
      <td style="border-left: 2px solid #999;">0.7372 ± 0.0420〔K1/S42A/S2026A〕</td>
      <td>0.6777 ± 0.0858〔K1/S42A/S2026A〕</td>
      <td>0.8268 ± 0.0109〔K1/S42A/S2026A〕</td>
      <td>0.2083 ± 0.0445〔K1/S42A/S2026A〕</td>
      <td>0.1925 ± 0.0205〔K1/S42A/S2026A〕</td>
      <td>0.3313 ± 0.0568〔K1/S42A/S2026A〕</td>
      <td>0.0543 ± 0.0089〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.7713 ± 0.0835〔K2/S42C/S2026B〕</td>
      <td>0.7065 ± 0.0808〔K2/S42C/S2026B〕</td>
      <td>0.8729 ± 0.0562〔K2/S42C/S2026B〕</td>
      <td>0.3078 ± 0.1559〔K2/S42C/S2026B〕</td>
      <td>0.3134 ± 0.1464〔K2/S42C/S2026B〕</td>
      <td>0.4424 ± 0.1879〔K2/S42C/S2026B〕</td>
      <td>0.0473 ± 0.0070〔K2/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8079 ± 0.0157〔K1/S42A/S2026A〕</td>
      <td>0.7597 ± 0.0148〔K1/S42A/S2026A〕</td>
      <td>0.8783 ± 0.1126〔K1/S42A/S2026A〕</td>
      <td>0.5889 ± 0.1171〔K1/S42A/S2026A〕</td>
      <td>0.4778 ± 0.0192〔K1/S42A/S2026A〕</td>
      <td>0.6930 ± 0.0515〔K1/S42A/S2026A〕</td>
      <td>0.0857 ± 0.0857〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">OmniAnomaly</th>
      <td style="border-left: 2px solid #999;">0.7428 ± 0.0355〔K1/S42A/S2026A〕</td>
      <td>0.6874 ± 0.0636〔K1/S42A/S2026A〕</td>
      <td>0.8383 ± 0.0180〔K1/S42A/S2026A〕</td>
      <td>0.2305 ± 0.0112〔K1/S42A/S2026A〕</td>
      <td>0.2199 ± 0.0251〔K1/S42A/S2026A〕</td>
      <td>0.3614 ± 0.0125〔K1/S42A/S2026A〕</td>
      <td>0.0559 ± 0.0094〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.5797 ± 0.0193〔K1/S42A/S2026A〕</td>
      <td>0.5243 ± 0.0238〔K1/S42A/S2026A〕</td>
      <td>0.6222 ± 0.0671〔K1/S42A/S2026A〕</td>
      <td>0.0515 ± 0.0057〔K1/S42A/S2026A〕</td>
      <td>0.0613 ± 0.0131〔K1/S42A/S2026A〕</td>
      <td>0.0951 ± 0.0105〔K1/S42A/S2026A〕</td>
      <td>0.0389 ± 0.0068〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.4528 ± 0.0573〔K2/S42B/S2026B〕</td>
      <td>0.4133 ± 0.0338〔K2/S42B/S2026B〕</td>
      <td>0.4286 ± 0.5151〔K2/S42B/S2026B〕</td>
      <td>0.0444 ± 0.0385〔K2/S42B/S2026B〕</td>
      <td>0.0556 ± 0.0694〔K2/S42B/S2026B〕</td>
      <td>0.0777 ± 0.0678〔K2/S42B/S2026B〕</td>
      <td>0.0667 ± 0.0719〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">DCdetector</th>
      <td style="border-left: 2px solid #999;">0.5434 ± 0.0084〔K2/S42B/S2026B〕</td>
      <td>0.5129 ± 0.0051〔K2/S42B/S2026B〕</td>
      <td>0.4421 ± 0.0495〔K2/S42B/S2026B〕</td>
      <td>0.0366 ± 0.0073〔K2/S42B/S2026B〕</td>
      <td>0.0304 ± 0.0105〔K2/S42B/S2026B〕</td>
      <td>0.0676 ± 0.0131〔K2/S42B/S2026B〕</td>
      <td>0.0572 ± 0.0004〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.6021 ± 0.0048〔K3/S42C/S2026B〕</td>
      <td>0.5738 ± 0.0070〔K3/S42C/S2026B〕</td>
      <td>0.5680 ± 0.0169〔K3/S42C/S2026B〕</td>
      <td>0.0568 ± 0.0035〔K3/S42C/S2026B〕</td>
      <td>0.0485 ± 0.0070〔K3/S42C/S2026B〕</td>
      <td>0.1033 ± 0.0060〔K3/S42C/S2026B〕</td>
      <td>0.0537 ± 0.0007〔K3/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.4562 ± 0.0256〔K2/S42B/S2026B〕</td>
      <td>0.4619 ± 0.0243〔K2/S42B/S2026B〕</td>
      <td>0.2500 ± 0.2500〔K2/S42B/S2026B〕</td>
      <td>0.0222 ± 0.0192〔K2/S42B/S2026B〕</td>
      <td>0.0222 ± 0.0192〔K2/S42B/S2026B〕</td>
      <td>0.0404 ± 0.0351〔K2/S42B/S2026B〕</td>
      <td>0.0476 ± 0.0330〔K2/S42B/S2026B〕</td>
    </tr>
    <tr><th scope="row">Deep SVDD</th>
      <td style="border-left: 2px solid #999;"><strong>0.8562 ± 0.0173</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.8390 ± 0.0362</strong>〔K1/S42A/S2026A〕</td>
      <td>0.8838 ± 0.0118〔K1/S42A/S2026A〕</td>
      <td><strong>0.4024 ± 0.0200</strong>〔K1/S42A/S2026A〕</td>
      <td>0.3421 ± 0.0279〔K1/S42A/S2026A〕</td>
      <td><strong>0.5527 ± 0.0172</strong>〔K1/S42A/S2026A〕</td>
      <td>0.0665 ± 0.0103〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.6111 ± 0.0034〔K2/S42C/S2026B〕</td>
      <td>0.5580 ± 0.0049〔K2/S42C/S2026B〕</td>
      <td>0.6571 ± 0.0225〔K2/S42C/S2026B〕</td>
      <td>0.0563 ± 0.0091〔K2/S42C/S2026B〕</td>
      <td>0.0762 ± 0.0051〔K2/S42C/S2026B〕</td>
      <td>0.1036 ± 0.0157〔K2/S42C/S2026B〕</td>
      <td>0.0363 ± 0.0023〔K2/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8237 ± 0.0194〔K1/S42A/S2026A〕</td>
      <td>0.7673 ± 0.0216〔K1/S42A/S2026A〕</td>
      <td>0.8881 ± 0.0433〔K1/S42A/S2026A〕</td>
      <td>0.5889 ± 0.0839〔K1/S42A/S2026A〕</td>
      <td>0.5667 ± 0.0577〔K1/S42A/S2026A〕</td>
      <td>0.7043 ± 0.0513〔K1/S42A/S2026A〕</td>
      <td>0.0667 ± 0.0330〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">Isolation Forest</th>
      <td style="border-left: 2px solid #999;">0.7142 ± 0.0079〔K1/S42A/S2026A〕</td>
      <td>0.6521 ± 0.0101〔K1/S42A/S2026A〕</td>
      <td>0.8238 ± 0.0042〔K1/S42A/S2026A〕</td>
      <td>0.2092 ± 0.0115〔K1/S42A/S2026A〕</td>
      <td>0.1846 ± 0.0072〔K1/S42A/S2026A〕</td>
      <td>0.3335 ± 0.0151〔K1/S42A/S2026A〕</td>
      <td>0.0559 ± 0.0016〔K1/S42A/S2026A〕</td>
      <td style="border-left: 2px solid #999;">0.5569 ± 0.0081〔K2/S42C/S2026B〕</td>
      <td>0.5186 ± 0.0070〔K2/S42C/S2026B〕</td>
      <td>0.5041 ± 0.0446〔K2/S42C/S2026B〕</td>
      <td>0.0275 ± 0.0016〔K2/S42C/S2026B〕</td>
      <td>0.0464 ± 0.0033〔K2/S42C/S2026B〕</td>
      <td>0.0522 ± 0.0032〔K2/S42C/S2026B〕</td>
      <td><strong>0.0338 ± 0.0040</strong>〔K2/S42C/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.4858 ± 0.0168〔K2/S42C/S2026B〕</td>
      <td>0.4479 ± 0.0155〔K2/S42C/S2026B〕</td>
      <td>0.7778 ± 0.1925〔K2/S42C/S2026B〕</td>
      <td>0.0556 ± 0.0192〔K2/S42C/S2026B〕</td>
      <td>0.0778 ± 0.0192〔K2/S42C/S2026B〕</td>
      <td>0.1023 ± 0.0327〔K2/S42C/S2026B〕</td>
      <td><strong>0.0190 ± 0.0165</strong>〔K2/S42C/S2026B〕</td>
    </tr>
    <tr><th scope="row">AxonAD</th>
      <td style="border-left: 2px solid #999;">0.5997 ± 0.0623〔AX3407/AX42/AX2026〕</td>
      <td>0.5437 ± 0.0526〔AX3407/AX42/AX2026〕</td>
      <td>0.6688 ± 0.1047〔AX3407/AX42/AX2026〕</td>
      <td>0.0716 ± 0.0586〔AX3407/AX42/AX2026〕</td>
      <td>0.0843 ± 0.0503〔AX3407/AX42/AX2026〕</td>
      <td>0.1263 ± 0.0956〔AX3407/AX42/AX2026〕</td>
      <td><strong>0.0358 ± 0.0095</strong>〔AX3407/AX42/AX2026〕</td>
      <td style="border-left: 2px solid #999;">0.8295 ± 0.0177〔AX3407/AX42/AX2026〕</td>
      <td>0.7746 ± 0.0206〔AX3407/AX42/AX2026〕</td>
      <td>0.9108 ± 0.0160〔AX3407/AX42/AX2026〕</td>
      <td>0.3658 ± 0.0585〔AX3407/AX42/AX2026〕</td>
      <td>0.3870 ± 0.0659〔AX3407/AX42/AX2026〕</td>
      <td>0.5204 ± 0.0599〔AX3407/AX42/AX2026〕</td>
      <td>0.0442 ± 0.0073〔AX3407/AX42/AX2026〕</td>
      <td style="border-left: 2px solid #999;">0.8065 ± 0.0092〔AX3407/AX42/AX2026〕</td>
      <td>0.7371 ± 0.0085〔AX3407/AX42/AX2026〕</td>
      <td>0.7967 ± 0.0956〔AX3407/AX42/AX2026〕</td>
      <td>0.6111 ± 0.0385〔AX3407/AX42/AX2026〕</td>
      <td>0.5333 ± 0.0333〔AX3407/AX42/AX2026〕</td>
      <td>0.6881 ± 0.0192〔AX3407/AX42/AX2026〕</td>
      <td>0.1429 ± 0.0857〔AX3407/AX42/AX2026〕</td>
    </tr>
  </tbody>
</table>

J3 相对同权重 A0 的 AP 在 LFP、NCM 分别提高 0.0185、0.0063，95% 配对车辆区间分别为 [0.0092, 0.0284]、[0.0040, 0.0087]。Brand1 的差值为 −0.0030，区间 [−0.0434, 0.0327]。NCM 的 J3 AP 高于表内正式外部模型和 RCR-Scale。LFP 的 Deep SVDD 与 Brand1 的 A0 Raw-MSE 的 AP 均高于 J3。

AxonAD 采用固定版本的作者实现和 100 点窗口，保留每窗的重构与 JEPA 联合评分。三种子使用同一冻结电池数据与正常训练集拟合的 MinMax，正常验证集确定各次运行的 P95 报警阈值。LFP、NCM 对窗口分数做片段内 Top 5% 聚合，Brand1 每片段取首尾两个窗中的较高分，再对同车片段做 Top 5% 聚合。九个单元的验证与测试对象均按 ID 和标签与 STR-CAS 核对。AX3407、AX42、AX2026 的 Kaggle 脚本版本 ID 依次为 `381667104`、`381857002`、`381857044`。[参数审查](BATTERY_AXONAD_CATCH_PROTOCOL_AUDIT_20261212.md) · [AX3407 核验记录](../../../runs/kaggle_downloads/battery_axonad_catch_20261212/axonad_v1_sv381667104/verified.json) · [AX42 核验记录](../../../runs/kaggle_downloads/battery_axonad_multiseed_20261213/axonad_s42_v1_sv381857002/verified.json) · [AX2026 核验记录](../../../runs/kaggle_downloads/battery_axonad_multiseed_20261213/axonad_s2026_v1_sv381857044/verified.json) · [逐种子指标与分数索引](../../../runs/kaggle_downloads/battery_axonad_multiseed_20261213/formal_comparison_per_seed.csv)

在 LFP 上，AxonAD 的固定阈值误报率为 3.58%，故障召回率为 7.16%。当统一约束测试误报率不超过 5% 时，AxonAD 和 STR-CAS 的召回率分别为 8.43% 和 37.13%。在 NCM 上，AxonAD 与 TranAD 的平均 AP 均约为 0.8295，STR-CAS 为 0.8555，且 R@5% 比 AxonAD 高 10.37 个百分点。Brand1 上，AxonAD 的 AP 为 0.8065，R@5% 为 53.33%，STR-CAS 对应为 0.8482 和 63.33%。

#### AxonAD 首轮耗时与峰值显存

九个正式单元均在 Kaggle Tesla T4 上以 FP32 运行，每个单元使用一张卡。第 1 轮计时从训练批次开始，到正常验证和当轮权重保存结束。显存按整个单元采集，涵盖首批检查、训练、验证和评分。allocated 为 PyTorch 实际分配峰值，reserved 为缓存分配器保留峰值，归档只记录整单元峰值。

| 数据集 | 第 1 轮，3407（s） | 第 1 轮，42（s） | 第 1 轮，2026（s） | 三种子均值 ± 样本标准差（s） | 整单元峰值 allocated / reserved（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFP | 310.45 | 319.65 | 329.69 | 319.93 ± 9.62 | 198.18 / 256.00 |
| NCM | 75.14 | 73.31 | 76.13 | 74.86 ± 1.43 | 198.18 / 256.00 |
| Brand1 | 147.86 | 145.46 | 156.69 | 150.00 ± 5.91 | 198.18 / 256.00 |

三种子的显存峰值记录一致。首次提交的 seed 3407 中，LFP、NCM、Brand1 的完整单元耗时依次为 27.24、6.65、11.38 分钟，计时范围为单元首批检查至评分结束。三个数值分别对应独立 GPU 工作进程。[LFP 原始效率记录](../../../runs/kaggle_downloads/battery_axonad_catch_20261212/axonad_v1_sv381667104/cells/LFP_s3407/efficiency.json) · [NCM 原始效率记录](../../../runs/kaggle_downloads/battery_axonad_catch_20261212/axonad_v1_sv381667104/cells/NCM_s3407/efficiency.json) · [Brand1 原始效率记录](../../../runs/kaggle_downloads/battery_axonad_catch_20261212/axonad_v1_sv381667104/cells/Brand1_s3407/efficiency.json)

#### CATCH 正式对比进度

CATCH 使用固定版本的作者实现、GECCO 96 点结构和已确认的 3 轮训练预算。下表为已核验的 seed 3407 结果，统计口径与主要候选对比表一致。seed 42 和 2026 已按同一协议提交 Kaggle，三种子汇总待核验后更新。[参数审查](BATTERY_AXONAD_CATCH_PROTOCOL_AUDIT_20261212.md) · [CATCH3407 核验记录（脚本版本 381667132）](../../../runs/kaggle_downloads/battery_axonad_catch_20261212/catch_v1_sv381667132/verified.json) · [CATCH42](https://www.kaggle.com/code/chenmjdaisy/battery-catch-formal-42-20261213) · [CATCH2026](https://www.kaggle.com/code/chenmjdaisy/battery-catch-formal-2026-20261213)

| 数据集 | 种子 | AP | AUROC | P | R | R@5% | F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LFP | 3407 | 0.6728 | 0.5463 | 0.8240 | 0.2288 | 0.1951 | 0.3582 | 0.0612 |
| NCM | 3407 | 0.5442 | 0.4366 | 0.6619 | 0.0490 | 0.0661 | 0.0913 | 0.0312 |
| Brand1 | 3407 | 0.5226 | 0.5124 | 0.5556 | 0.1667 | 0.0667 | 0.2564 | 0.1143 |

### 3.4.3 ROC 与 PR 曲线分析

为进一步分析不同判别阈值下的异常检测性能，本文选取 Deep SVDD、MTAD-GAT 和 TranAD 三种代表性对比模型，绘制其与 STR-CAS 在三个数据集上的 ROC 与 PR 曲线。ROC 展示完整误报率区间内的召回变化，PR 展示完整召回区间内的精确率变化。结合电池异常检测的误报控制要求，分析重点包括误报率不超过 5% 时的检出表现。

![STR-CAS、Deep SVDD、MTAD-GAT 和 TranAD 在三个数据集上的 ROC 曲线与 PR 曲线](../../figures/str-cas-roc-pr/str-cas-roc-pr.png)

**各模型在不同数据集上的 ROC 曲线与 PR 曲线**　从上至下依次为 LFP、NCM 和 Brand1，左右两列分别为 ROC 和 PR，横轴均覆盖 0–1。曲线在种子 3407、42 和 2026 上按指标坐标作阶梯对齐，再等权平均。LFP 和 NCM 按片段统计，Brand1 按车辆统计。[正文矢量 PDF](../../figures/str-cas-roc-pr/str_cas_roc_pr.pdf) · [八模型完整曲线（附录）](../../figures/str-cas-roc-pr/str_cas_roc_pr_all_models.pdf) · [曲线坐标与种子标准差](../../figures/str-cas-roc-pr/curve_plot_data.csv)

LFP 上，误报率为 0.02 时，STR-CAS 的召回率为 0.263，高于 Deep SVDD 的 0.210。两者的精确率在召回率为 0.50 时接近。召回率增至 0.80 时，Deep SVDD 的精确率为 0.806，高于 STR-CAS 的 0.735。Deep SVDD 在较高召回区间保持精确率的能力，解释了它为何取得更高的 AP。STR-CAS 则在严格的误报预算下检出了更多故障。

NCM 上，STR-CAS 与 TranAD 的低误报 ROC 曲线局部交叉，在误报率为 0.03 时两者召回率接近。误报率增至 0.04 时，二者的召回率分别为 0.465 和 0.433。PR 曲线在较低召回区间同样接近，召回率增至 0.60 时，STR-CAS 的精确率为 0.851，TranAD 为 0.771。STR-CAS 在扩大故障覆盖的过程中表现出更明显的精确率优势。

Brand1 按车辆评价，35 辆正常测试车使误报率的最小非零步长为 1/35，约为 0.0286。零误报时，STR-CAS 的平均召回率为 0.611，Deep SVDD 为 0.544。STR-CAS 在召回率为 0.60 时的平均精确率为 1.000。召回率增至 0.80 时，其精确率降至 0.541，低于 MTAD-GAT 的 0.600。完整 ROC 曲线在更高误报率下存在交叉，正文中的优势主要体现在严格误报控制下的故障检出。[图中工作点数据](../../figures/str-cas-roc-pr/curve_landmarks.csv)

### 3.4.4 不同运行工况下检测性能分析

本节比较 STR-CAS、MTAD-GAT、TranAD 和 Anomaly Transformer 在 LFP、NCM 上的异常分数分布及固定阈值下的检测性能。沿用研究动机中的工况分组，以完整运行片段的平均绝对电流变化率分组。G1、G2、G3 和 G4 分别对应 `[0,0.01)`、`[0.01,0.1)`、`[0.1,1)` 和 `[1,+\infty)` A/s。每个片段对应一个正式异常分数。

**不同工况组的测试样本数量**

| 数据集 | 样本类别 | G1 | G2 | G3 | G4 | 合计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LFP | 正常样本 | 638 | 76 | 187 | 684 | 1,585 |
| LFP | 故障样本 | 855 | 86 | 121 | 922 | 1,984 |
| NCM | 正常样本 | 139 | 428 | 164 | 777 | 1,508 |
| NCM | 故障样本 | 388 | 346 | 268 | 875 | 1,877 |

[LaTeX 样本数表](../../figures/str-cas-condition/condition_sample_counts.tex)

**异常分数分布对比**

![不同运行工况下各模型的异常分数分布](../../figures/str-cas-condition/str_cas_condition_boxplots.png)

图中使用 seed 3407 的正式异常分数，各面板的橙色虚线为该模型 G1 故障分数的中位数。三个外部模型使用对数纵轴，STR-CAS 使用保留负值的线性纵轴。分数比较在各模型内部进行。[矢量 PDF](../../figures/str-cas-condition/str_cas_condition_boxplots.pdf) · [分组分数统计](../../figures/str-cas-condition/condition_boxplot_statistics.csv)

LFP 上，STR-CAS 在 G2–G4 的正常分数中位数均低于 G1 故障中位数，G4 正常片段超过该参照的比例为 23.98%（164/684），MTAD-GAT 和 AT 分别为 100.00% 和 99.27%。NCM 上，STR-CAS 的对应比例为 0.90%（7/777），MTAD-GAT 为 58.04%，TranAD 和 AT 分别为 1.67% 和 7.46%。STR-CAS 在两个数据集的四个工况组内均保持故障分数中位数高于正常分数中位数，组内 AUROC 在 LFP 为 0.671–0.798，在 NCM 为 0.790–0.938。

**误报率与召回率对比**

![不同运行工况下各模型的误报率与召回率](../../figures/str-cas-condition/str_cas_condition_performance.png)

各模型和种子使用各自归档的正常验证集 P95 报警阈值。各柱为三个种子的均值，误差线为样本标准差。误报率面板的灰色虚线对应正常验证集的名义误报水平 0.05。[矢量 PDF](../../figures/str-cas-condition/str_cas_condition_performance.pdf) · [均值与标准差](../../figures/str-cas-condition/condition_performance_summary.csv) · [逐种子混淆计数与阈值](../../figures/str-cas-condition/condition_per_seed.csv)

LFP 的 G4 中，STR-CAS 的误报率为 4.87%，低于 MTAD-GAT 的 11.60%、TranAD 的 8.58% 和 AT 的 6.63%。其召回率为 36.84%，高于 AT 的 32.21%，低于 MTAD-GAT 和 TranAD 的 45.41% 和 44.72%。LFP 的 G2 仅含 76 个正常片段和 86 个故障片段，STR-CAS 在该组的误报率和召回率跨种子标准差分别为 5.74 和 16.15 个百分点。

NCM 上，STR-CAS 在四个工况组的固定阈值召回率均高于三个对比模型。其中 G4 召回率为 42.06%，TranAD 为 38.17%，两者误报率分别为 5.36% 和 4.68%。G3 的 STR-CAS 召回率为 52.86%，误报率同时达到 10.16%。结合分数组图，STR-CAS 在部分工况缓解了跨工况分数重叠，固定阈值下的误报和召回得失仍随数据集和工况变化。

### 3.4.5 典型运行片段的异常检测结果分析

采用 LFP 的 seed 3407 正式分数和正常验证 P95 报警阈值。G4 正常片段中有 66 例由 MTAD-GAT 误报、由 STR-CAS 正确判别。G1 故障片段中有 275 例由 MTAD-GAT 漏检、由 STR-CAS 检出。在两类案例的 STR-CAS 分数中间两个四分位内配对，要求片段点数相差不超过 2%，再选择分数秩最接近各类中位数的一对。左列为车辆 111 的 `discharge_8`，共 706 点和 117.50 min。右列为车辆 54 的 `charge_10`，共 713 点和 118.67 min，片段标签为高内阻故障。[筛选记录](../../figures/str-cas-case-study/case_provenance.json)

![典型运行片段的监测数据与局部异常分数](../../figures/str-cas-case-study/str_cas_lfp_case_study.png)

四行从上至下分别展示总电流、单体压差、MTAD-GAT 局部分数和 STR-CAS 局部分数。单体压差为同一时刻最高单体电压与最低单体电压之差，两列采用相同纵轴范围。MTAD-GAT 按预测目标时刻对齐，STR-CAS 按重构窗口末端对齐。实心点为片段 Top 5% 聚合使用的局部分数。阴影分别标出约 5 min 内平均绝对电流变化率最大和平均单体压差最大的观测时段。故障标签的粒度为整个运行片段。[矢量 PDF](../../figures/str-cas-case-study/str_cas_lfp_case_study.pdf) · [片段分数、阈值与检测结果](../../figures/str-cas-case-study/case_summary.csv)

G4 正常片段在 27.50–32.33 min 的电流变化最剧烈，MTAD-GAT 的最高局部分数出现在其中的 31.17 min，参与聚合的 31 个分数有 8 个落在该时段。MTAD-GAT 的片段分数为 0.0983，超过其阈值 0.0765。STR-CAS 的片段分数为 −0.2037，低于其阈值 0.7803。

G1 高内阻故障片段的电流约为 −15.2 至 −14.6 A，最高与最低单体电压的差值在该片段内为 27–66 mV。STR-CAS 的 Top 5% 窗口末端集中在 60.50–65.83 min，片段分数为 2.2626，超过其阈值。MTAD-GAT 的片段分数为 0.0267，低于其阈值。最大平均压差出现在 16.67–21.50 min，早于 STR-CAS 的高分窗口。

在同一种子的 G1 中，STR-CAS 仍漏检了 579 个故障片段，其中低容量故障为 232/236。两列时序图用于说明上述两类判别结果，故障类型间的检出差异依据完整组内统计判断。[各类型 G1 计数](../../figures/str-cas-case-study/case_provenance.json)

### 主要候选消融表

J0–J4 的参照拟合共用同种子正常训练窗索引。去变量图、去时序编码分别使用已归档的消融骨干权重，在相同正常训练窗上各自拟合同一四维 J3 参照。

<table>
  <thead>
    <tr><th rowspan="2">消融方法</th><th colspan="7">LFP</th><th colspan="7">NCM</th><th colspan="7">Brand1</th></tr>
    <tr><th style="border-left: 2px solid #999;">AP</th><th>AUROC</th><th>P</th><th>R</th><th>R@5%</th><th>F1</th><th>FPR</th><th style="border-left: 2px solid #999;">AP</th><th>AUROC</th><th>P</th><th>R</th><th>R@5%</th><th>F1</th><th>FPR</th><th style="border-left: 2px solid #999;">AP</th><th>AUROC</th><th>P</th><th>R</th><th>R@5%</th><th>F1</th><th>FPR</th></tr>
  </thead>
  <tbody>
    <tr><th scope="row">A0 + 四维条件 P95（J3，主要候选）</th>
      <td style="border-left: 2px solid #999;">0.8465 ± 0.0350〔rcr-j3-validation-v1〕</td>
      <td>0.8030 ± 0.0718〔rcr-j3-validation-v1〕</td>
      <td>0.9039 ± 0.0185〔rcr-j3-validation-v1〕</td>
      <td>0.3597 ± 0.0179〔rcr-j3-validation-v1〕</td>
      <td>0.3713 ± 0.0432〔rcr-j3-validation-v1〕</td>
      <td>0.5145 ± 0.0207〔rcr-j3-validation-v1〕</td>
      <td>0.0477 ± 0.0084〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8555 ± 0.0213〔rcr-j3-validation-v1〕</td>
      <td>0.7988 ± 0.0294〔rcr-j3-validation-v1〕</td>
      <td>0.9171 ± 0.0051〔rcr-j3-validation-v1〕</td>
      <td>0.5120 ± 0.0454〔rcr-j3-validation-v1〕</td>
      <td>0.4907 ± 0.0440〔rcr-j3-validation-v1〕</td>
      <td><strong>0.6564 ± 0.0378</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.0575 ± 0.0034〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8482 ± 0.0128〔rcr-j3-validation-v1〕</td>
      <td>0.7787 ± 0.0305〔rcr-j3-validation-v1〕</td>
      <td>0.8653 ± 0.0758〔rcr-j3-validation-v1〕</td>
      <td>0.6778 ± 0.0192〔rcr-j3-validation-v1〕</td>
      <td>0.6333 ± 0.0000〔rcr-j3-validation-v1〕</td>
      <td><strong>0.7584 ± 0.0187</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.0952 ± 0.0660〔rcr-j3-validation-v1〕</td>
    </tr>
    <tr><th scope="row">A0 Raw-MSE</th>
      <td style="border-left: 2px solid #999;">0.8279 ± 0.0266〔K2/S42B/S2026B〕</td>
      <td>0.7874 ± 0.0563〔K2/S42B/S2026B〕</td>
      <td>0.8914 ± 0.0117〔K2/S42B/S2026B〕</td>
      <td>0.3162 ± 0.0215〔K2/S42B/S2026B〕</td>
      <td>0.3244 ± 0.0182〔K2/S42B/S2026B〕</td>
      <td>0.4665 ± 0.0226〔K2/S42B/S2026B〕</td>
      <td>0.0484 ± 0.0076〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0217〔K2/S42B/S2026B〕</td>
      <td>0.7911 ± 0.0300〔K2/S42B/S2026B〕</td>
      <td><strong>0.9206 ± 0.0035</strong>〔K2/S42B/S2026B〕</td>
      <td>0.4894 ± 0.0507〔K2/S42B/S2026B〕</td>
      <td>0.4797 ± 0.0385〔K2/S42B/S2026B〕</td>
      <td>0.6381 ± 0.0433〔K2/S42B/S2026B〕</td>
      <td>0.0524 ± 0.0033〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8512 ± 0.0080</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.7921 ± 0.0093</strong>〔K1/S42A/S2026A〕</td>
      <td><strong>0.8843 ± 0.0597</strong>〔K1/S42A/S2026A〕</td>
      <td>0.6556 ± 0.0192〔K1/S42A/S2026A〕</td>
      <td>0.6444 ± 0.0192〔K1/S42A/S2026A〕</td>
      <td>0.7518 ± 0.0100〔K1/S42A/S2026A〕</td>
      <td><strong>0.0762 ± 0.0436</strong>〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">RCR-Scale</th>
      <td style="border-left: 2px solid #999;">0.8379 ± 0.0071〔K2/S42B/S2026B〕</td>
      <td><strong>0.8110 ± 0.0050</strong>〔K2/S42B/S2026B〕</td>
      <td>0.8954 ± 0.0076〔K2/S42B/S2026B〕</td>
      <td>0.3293 ± 0.0293〔K2/S42B/S2026B〕</td>
      <td>0.3360 ± 0.0222〔K2/S42B/S2026B〕</td>
      <td>0.4810 ± 0.0310〔K2/S42B/S2026B〕</td>
      <td>0.0482 ± 0.0057〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8494 ± 0.0173〔K2/S42B/S2026B〕</td>
      <td>0.7902 ± 0.0253〔K2/S42B/S2026B〕</td>
      <td>0.9202 ± 0.0046〔K2/S42B/S2026B〕</td>
      <td>0.4754 ± 0.0374〔K2/S42B/S2026B〕</td>
      <td>0.4738 ± 0.0249〔K2/S42B/S2026B〕</td>
      <td>0.6263 ± 0.0311〔K2/S42B/S2026B〕</td>
      <td><strong>0.0515 ± 0.0070</strong>〔K2/S42B/S2026B〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0098〔K1/S42A/S2026A〕</td>
      <td>0.7902 ± 0.0130〔K1/S42A/S2026A〕</td>
      <td>0.8814 ± 0.0591〔K1/S42A/S2026A〕</td>
      <td>0.6333 ± 0.0333〔K1/S42A/S2026A〕</td>
      <td>0.6333 ± 0.0333〔K1/S42A/S2026A〕</td>
      <td>0.7354 ± 0.0050〔K1/S42A/S2026A〕</td>
      <td><strong>0.0762 ± 0.0436</strong>〔K1/S42A/S2026A〕</td>
    </tr>
    <tr><th scope="row">J0 全局 P95</th>
      <td style="border-left: 2px solid #999;">0.8288 ± 0.0272〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7879 ± 0.0570〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8920 ± 0.0106〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3184 ± 0.0189〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3264 ± 0.0153〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4690 ± 0.0198〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0484 ± 0.0069〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8492 ± 0.0217〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7911 ± 0.0300〔battery-condition-reference-ablation-v1〕</td>
      <td>0.9197 ± 0.0040〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4901 ± 0.0504〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4790 ± 0.0393〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6386 ± 0.0433〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0531 ± 0.0027〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8462 ± 0.0056〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7775 ± 0.0104〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8240 ± 0.0508〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6667 ± 0.0000〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6333 ± 0.0000〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7366 ± 0.0205〔battery-condition-reference-ablation-v1〕</td>
      <td>0.1238 ± 0.0436〔battery-condition-reference-ablation-v1〕</td>
    </tr>
    <tr><th scope="row">J1 单一动态特征分箱 P95</th>
      <td style="border-left: 2px solid #999;">0.8392 ± 0.0329〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8042 ± 0.0613〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8928 ± 0.0134〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3322 ± 0.0134〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3359 ± 0.0125〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4840 ± 0.0140〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0501 ± 0.0076〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8522 ± 0.0219〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7942 ± 0.0302〔battery-condition-reference-ablation-v1〕</td>
      <td>0.9170 ± 0.0030〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4990 ± 0.0536〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4862 ± 0.0468〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6451 ± 0.0437〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0564 ± 0.0081〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8507 ± 0.0165〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7854 ± 0.0317〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7798 ± 0.0844〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.6889 ± 0.0192</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.6556 ± 0.0192</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7305 ± 0.0444〔battery-condition-reference-ablation-v1〕</td>
      <td>0.1714 ± 0.0756〔battery-condition-reference-ablation-v1〕</td>
    </tr>
    <tr><th scope="row">J2 单一动态特征连续 P95</th>
      <td style="border-left: 2px solid #999;">0.8312 ± 0.0317〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7945 ± 0.0637〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8928 ± 0.0108〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3150 ± 0.0214〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3219 ± 0.0104〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4654 ± 0.0227〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0475 ± 0.0077〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8496 ± 0.0207〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7906 ± 0.0288〔battery-condition-reference-ablation-v1〕</td>
      <td>0.9158 ± 0.0042〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4996 ± 0.0426〔battery-condition-reference-ablation-v1〕</td>
      <td>0.4839 ± 0.0400〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6458 ± 0.0362〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0570 ± 0.0024〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8498 ± 0.0154〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7816 ± 0.0346〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8479 ± 0.0703〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6556 ± 0.0192〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6333 ± 0.0000〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7380 ± 0.0211〔battery-condition-reference-ablation-v1〕</td>
      <td>0.1048 ± 0.0595〔battery-condition-reference-ablation-v1〕</td>
    </tr>
    <tr><th scope="row">J4 八维连续 P95</th>
      <td style="border-left: 2px solid #999;"><strong>0.8496 ± 0.0356</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8054 ± 0.0772〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.9075 ± 0.0125</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td>0.3641 ± 0.0378〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.3829 ± 0.0479</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td>0.5191 ± 0.0406〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.0461 ± 0.0025</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;"><strong>0.8585 ± 0.0210</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.8036 ± 0.0283</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td>0.9199 ± 0.0046〔battery-condition-reference-ablation-v1〕</td>
      <td>0.5104 ± 0.0434〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.5013 ± 0.0372</strong>〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6557 ± 0.0343〔battery-condition-reference-ablation-v1〕</td>
      <td>0.0555 ± 0.0079〔battery-condition-reference-ablation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8082 ± 0.0065〔battery-condition-reference-ablation-v1〕</td>
      <td>0.7362 ± 0.0176〔battery-condition-reference-ablation-v1〕</td>
      <td>0.8593 ± 0.0756〔battery-condition-reference-ablation-v1〕</td>
      <td>0.5333 ± 0.0333〔battery-condition-reference-ablation-v1〕</td>
      <td>0.5333 ± 0.0333〔battery-condition-reference-ablation-v1〕</td>
      <td>0.6578 ± 0.0444〔battery-condition-reference-ablation-v1〕</td>
      <td><strong>0.0762 ± 0.0436</strong>〔battery-condition-reference-ablation-v1〕</td>
    </tr>
    <tr><th scope="row">J3 固定原始高分窗口</th>
      <td style="border-left: 2px solid #999;">0.8369 ± 0.0296〔rcr-j3-validation-v1〕</td>
      <td>0.7874 ± 0.0586〔rcr-j3-validation-v1〕</td>
      <td>0.9050 ± 0.0159〔rcr-j3-validation-v1〕</td>
      <td><strong>0.3737 ± 0.0495</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.3725 ± 0.0417〔rcr-j3-validation-v1〕</td>
      <td><strong>0.5277 ± 0.0494</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.0490 ± 0.0091〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8547 ± 0.0215〔rcr-j3-validation-v1〕</td>
      <td>0.7980 ± 0.0297〔rcr-j3-validation-v1〕</td>
      <td>0.9158 ± 0.0029〔rcr-j3-validation-v1〕</td>
      <td><strong>0.5123 ± 0.0459</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.4868 ± 0.0427〔rcr-j3-validation-v1〕</td>
      <td>0.6563 ± 0.0376〔rcr-j3-validation-v1〕</td>
      <td>0.0586 ± 0.0041〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8482 ± 0.0128〔rcr-j3-validation-v1〕</td>
      <td>0.7787 ± 0.0305〔rcr-j3-validation-v1〕</td>
      <td>0.8653 ± 0.0758〔rcr-j3-validation-v1〕</td>
      <td>0.6778 ± 0.0192〔rcr-j3-validation-v1〕</td>
      <td>0.6333 ± 0.0000〔rcr-j3-validation-v1〕</td>
      <td><strong>0.7584 ± 0.0187</strong>〔rcr-j3-validation-v1〕</td>
      <td>0.0952 ± 0.0660〔rcr-j3-validation-v1〕</td>
    </tr>
    <tr><th scope="row">去变量图 + J3</th>
      <td style="border-left: 2px solid #999;">0.8023 ± 0.0532〔rcr-j3-validation-v1〕</td>
      <td>0.7376 ± 0.0981〔rcr-j3-validation-v1〕</td>
      <td>0.8936 ± 0.0085〔rcr-j3-validation-v1〕</td>
      <td>0.3238 ± 0.0122〔rcr-j3-validation-v1〕</td>
      <td>0.3315 ± 0.0112〔rcr-j3-validation-v1〕</td>
      <td>0.4752 ± 0.0123〔rcr-j3-validation-v1〕</td>
      <td>0.0484 ± 0.0057〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8567 ± 0.0191〔rcr-j3-validation-v1〕</td>
      <td>0.7941 ± 0.0205〔rcr-j3-validation-v1〕</td>
      <td>0.9192 ± 0.0082〔rcr-j3-validation-v1〕</td>
      <td>0.4925 ± 0.0697〔rcr-j3-validation-v1〕</td>
      <td>0.4848 ± 0.0582〔rcr-j3-validation-v1〕</td>
      <td>0.6394 ± 0.0607〔rcr-j3-validation-v1〕</td>
      <td>0.0537 ± 0.0076〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.8405 ± 0.0131〔rcr-j3-validation-v1〕</td>
      <td>0.7749 ± 0.0279〔rcr-j3-validation-v1〕</td>
      <td>0.7749 ± 0.0831〔rcr-j3-validation-v1〕</td>
      <td>0.6667 ± 0.0000〔rcr-j3-validation-v1〕</td>
      <td>0.6444 ± 0.0192〔rcr-j3-validation-v1〕</td>
      <td>0.7154 ± 0.0346〔rcr-j3-validation-v1〕</td>
      <td>0.1714 ± 0.0756〔rcr-j3-validation-v1〕</td>
    </tr>
    <tr><th scope="row">去时序编码 + J3</th>
      <td style="border-left: 2px solid #999;">0.8043 ± 0.0406〔rcr-j3-validation-v1〕</td>
      <td>0.7555 ± 0.0739〔rcr-j3-validation-v1〕</td>
      <td>0.8809 ± 0.0314〔rcr-j3-validation-v1〕</td>
      <td>0.3034 ± 0.0139〔rcr-j3-validation-v1〕</td>
      <td>0.2907 ± 0.0387〔rcr-j3-validation-v1〕</td>
      <td>0.4511 ± 0.0138〔rcr-j3-validation-v1〕</td>
      <td>0.0519 ± 0.0162〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.7527 ± 0.0642〔rcr-j3-validation-v1〕</td>
      <td>0.7096 ± 0.0509〔rcr-j3-validation-v1〕</td>
      <td>0.8342 ± 0.0475〔rcr-j3-validation-v1〕</td>
      <td>0.2532 ± 0.1482〔rcr-j3-validation-v1〕</td>
      <td>0.2124 ± 0.1390〔rcr-j3-validation-v1〕</td>
      <td>0.3754 ± 0.1800〔rcr-j3-validation-v1〕</td>
      <td>0.0559 ± 0.0188〔rcr-j3-validation-v1〕</td>
      <td style="border-left: 2px solid #999;">0.6461 ± 0.0976〔rcr-j3-validation-v1〕</td>
      <td>0.5841 ± 0.0855〔rcr-j3-validation-v1〕</td>
      <td>0.6575 ± 0.0535〔rcr-j3-validation-v1〕</td>
      <td>0.3667 ± 0.2517〔rcr-j3-validation-v1〕</td>
      <td>0.2111 ± 0.1171〔rcr-j3-validation-v1〕</td>
      <td>0.4379 ± 0.2385〔rcr-j3-validation-v1〕</td>
      <td>0.1524 ± 0.1003〔rcr-j3-validation-v1〕</td>
    </tr>
  </tbody>
</table>

J3 相比固定原始高分窗口，在 LFP、NCM 分别提高 0.0096、0.0008 AP。Brand1 每片段一窗，因此窗口重选对照数值一致。完整骨干相比去时序编码的 AP 在三个数据集均有增益，变量图的明确 AP 增益集中于 LFP。八维 J4 相比 J3 在 NCM 提高 0.0030 AP，Brand1 下降 0.0400。

J3 的 R@5% 在 LFP、NCM 上比 A0 分别提高 4.69、1.10 个百分点。Brand1 的差值为 −1.11 个百分点，配对区间含零。补录共复算 153 个去重后的方法、数据集与种子组合，其中 STR-CAS 与七种外部模型占 72 个。[逐种子 R@5% 核验结果](../../../runs/internal/rcr-j3-r-at-5-20261211/r_at_5_per_seed.csv)

[正式基线逐种子结果](../../../runs/kaggle_downloads/battery_multiseed_20261115/verified_results.csv) · [J3 对比、结构与重选](../../../runs/internal/rcr-j3-validation-v1/REPORT.md) · [J3 配对区间](../../../runs/internal/rcr-j3-validation-v1/paired.csv) · [工况输入消融](../../../runs/internal/battery-condition-reference-ablation-v1/REPORT.md) · [Brand1 八维退化归因](../../../runs/internal/brand1-j4-reference-attribution-v1/REPORT.md)

## STR-CAS 参数敏感性

条件参照分位数实验复用冻结的 STR-CAS 骨干和逐窗误差，在每个数据集的同一批 20,000 个正常训练窗口上拟合四维电流条件参照。各参照水平的报警阈值均取相应模型在正常验证集上的 P95。首批归档包含 P85、P90、P95、P97.5、P99，后续在同一批训练窗上补齐了 P80 的 9 个单元。九组 P95 对照与正式 J3 指标一致。

![条件分位数水平对异常检测性能的影响](../../figures/str-cas-quantile/str_cas_quantile_sensitivity.png)

**条件分位数水平对异常检测性能的影响**　横轴为条件参照分位数，纵轴为 AP、AUROC 和 Recall@5%。误差棒表示 seed 3407、42、2026 的样本标准差，灰色虚线标出默认 P95。图中展示 P80、P85、P90、P95、P99。五档取值下 LFP 的平均 AP 为 0.8465–0.8494。LFP 的平均 Recall@5% 在 P95 和 P99 下分别为 37.13% 和 39.67%，NCM 的五档结果为 48.96%–49.49%。Brand1 在 P80 至 P95 下均为 63.33%，P99 为 62.22%。[正文矢量图](../../figures/str-cas-quantile/str_cas_quantile_sensitivity.pdf) · [三种子绘图数据](../../figures/str-cas-quantile/sensitivity_plot_data.csv)

辅助拟合图使用 seed 3407 的四维回归系数，固定电流均值、极差和平均相邻绝对变化量为各自的正常训练均值，沿电流标准差绘制二维截面。横轴范围采用各数据集拟合样本中电流标准差的边际 P5–P95。[四维条件分位数截面](../../figures/str-cas-quantile/str_cas_quantile_fit_slice.pdf)

下表保留首批五档的归档结果。检测指标为三种子均值 ± 样本标准差。正常验证覆盖率按窗口统计，取三种子均值。

| 数据集 | 条件参照 | AP | AUROC | Recall@FPR≤5%（%） | 正常验证覆盖率 |
| --- | --- | ---: | ---: | ---: | ---: |
| LFP | P85 | 0.8481 ± 0.0337 | 0.8062 ± 0.0682 | 36.51 ± 2.40 | 85.50% |
| LFP | P90 | 0.8475 ± 0.0339 | 0.8053 ± 0.0690 | 36.54 ± 3.78 | 90.71% |
| LFP | **P95（默认）** | 0.8465 ± 0.0350 | 0.8030 ± 0.0718 | 37.13 ± 4.32 | 95.35% |
| LFP | P97.5 | 0.8460 ± 0.0361 | 0.8009 ± 0.0739 | 37.72 ± 4.19 | 97.71% |
| LFP | P99 | 0.8473 ± 0.0371 | 0.8002 ± 0.0758 | 39.67 ± 1.94 | 99.08% |
| NCM | P85 | 0.8560 ± 0.0216 | 0.7993 ± 0.0295 | 49.33 ± 3.94 | 86.21% |
| NCM | P90 | 0.8555 ± 0.0220 | 0.7989 ± 0.0300 | 49.17 ± 4.16 | 90.85% |
| NCM | **P95（默认）** | 0.8555 ± 0.0213 | 0.7988 ± 0.0294 | 49.07 ± 4.40 | 96.00% |
| NCM | P97.5 | 0.8546 ± 0.0210 | 0.7976 ± 0.0289 | 49.37 ± 4.09 | 98.26% |
| NCM | P99 | 0.8551 ± 0.0201 | 0.7985 ± 0.0279 | 48.96 ± 4.67 | 99.37% |
| Brand1 | P85 | 0.8496 ± 0.0149 | 0.7806 ± 0.0337 | 63.33 ± 0.00 | 84.47% |
| Brand1 | P90 | 0.8494 ± 0.0142 | 0.7800 ± 0.0325 | 63.33 ± 0.00 | 89.74% |
| Brand1 | **P95（默认）** | 0.8482 ± 0.0128 | 0.7787 ± 0.0305 | 63.33 ± 0.00 | 95.05% |
| Brand1 | P97.5 | 0.8471 ± 0.0138 | 0.7768 ± 0.0312 | 62.22 ± 1.92 | 97.60% |
| Brand1 | P99 | 0.8464 ± 0.0118 | 0.7765 ± 0.0285 | 62.22 ± 1.92 | 99.20% |

在 P85 至 P99 的范围内，LFP、NCM、Brand1 的三种子平均 AP 极差分别约为 0.0021、0.0014、0.0032。LFP 的低误报召回由 P85 的 36.51% 升至 P99 的 39.67%，NCM 各取值介于 48.96% 与 49.37% 之间，Brand1 在 P97.5 和 P99 降至 62.22%。预先确定的默认 P95 在三个数据集上的正常验证窗口覆盖率为 95.05%～96.00%。

<!-- STR-CAS structural sensitivity start -->
变量图嵌入维度与时序编码层数均已完成。两项各保留原 Kaggle 任务的 2 个已核验单元，并复用同一正式协议补齐 16 个单元。表中指标为三个种子的均值 ± 样本标准差，默认结构取自同批分位数实验的 P95 对照。

| 结构参数 | 数据集 | 取值 | AP | AUROC | Recall@FPR≤5%（%） |
| --- | --- | --- | ---: | ---: | ---: |
| 变量图嵌入维度 | LFP | 2 | 0.8715 ± 0.0123 | 0.8457 ± 0.0247 | 38.19 ± 1.68 |
| 变量图嵌入维度 | LFP | 4 | 0.8620 ± 0.0139 | 0.8300 ± 0.0243 | 38.58 ± 0.80 |
| 变量图嵌入维度 | LFP | **8（默认）** | 0.8465 ± 0.0350 | 0.8030 ± 0.0718 | 37.13 ± 4.32 |
| 变量图嵌入维度 | NCM | 2 | 0.8637 ± 0.0064 | 0.7976 ± 0.0123 | 52.25 ± 1.23 |
| 变量图嵌入维度 | NCM | 4 | 0.8474 ± 0.0192 | 0.7807 ± 0.0262 | 48.06 ± 4.88 |
| 变量图嵌入维度 | NCM | **8（默认）** | 0.8555 ± 0.0213 | 0.7988 ± 0.0294 | 49.07 ± 4.40 |
| 变量图嵌入维度 | Brand1 | 2 | 0.8358 ± 0.0144 | 0.7657 ± 0.0387 | 62.22 ± 3.85 |
| 变量图嵌入维度 | Brand1 | 4 | 0.8090 ± 0.0295 | 0.7394 ± 0.0329 | 56.67 ± 11.55 |
| 变量图嵌入维度 | Brand1 | **8（默认）** | 0.8482 ± 0.0128 | 0.7787 ± 0.0305 | 63.33 ± 0.00 |
| 时序编码层数 | LFP | 1 | 0.7971 ± 0.0400 | 0.7215 ± 0.0858 | 32.95 ± 2.06 |
| 时序编码层数 | LFP | **2（默认）** | 0.8465 ± 0.0350 | 0.8030 ± 0.0718 | 37.13 ± 4.32 |
| 时序编码层数 | LFP | 3 | 0.8545 ± 0.0365 | 0.8350 ± 0.0460 | 35.16 ± 4.52 |
| 时序编码层数 | NCM | 1 | 0.8576 ± 0.0155 | 0.7959 ± 0.0179 | 48.52 ± 4.62 |
| 时序编码层数 | NCM | **2（默认）** | 0.8555 ± 0.0213 | 0.7988 ± 0.0294 | 49.07 ± 4.40 |
| 时序编码层数 | NCM | 3 | 0.8624 ± 0.0205 | 0.7981 ± 0.0315 | 51.89 ± 4.16 |
| 时序编码层数 | Brand1 | 1 | 0.8303 ± 0.0128 | 0.7629 ± 0.0141 | 60.00 ± 3.33 |
| 时序编码层数 | Brand1 | **2（默认）** | 0.8482 ± 0.0128 | 0.7787 ± 0.0305 | 63.33 ± 0.00 |
| 时序编码层数 | Brand1 | 3 | 0.8467 ± 0.0050 | 0.7848 ± 0.0010 | 63.33 ± 3.33 |

[全部逐种子结果](../../../runs/internal/str-cas-sensitivity-20261209/verified_sensitivity_complete.csv) · [Graph 补跑核验](../../../runs/kaggle_downloads/str_cas_sensitivity_20261209/graph_retry_v1_sv380246434/verified.json) · [Temporal 补跑核验](../../../runs/kaggle_downloads/str_cas_sensitivity_20261209/temporal_retry_v1_sv380246548/verified.json)
<!-- STR-CAS structural sensitivity end -->

图嵌入维度从 8 降至 2 时，LFP 和 NCM 的平均 AP 分别提高 0.0250 和 0.0082，Brand1 下降 0.0124。时序编码从 2 层增至 3 层时，LFP 的平均 AP 提高 0.0080，低误报召回下降 1.97 个百分点。NCM 的两个指标分别提高 0.0069 和 2.82 个百分点，Brand1 的低误报召回均值持平。结构参数的收益随数据集和评价指标变化，表中保留预先设定的默认配置作为参照。

[分位数方案](../../../configs/internal/str-cas-sensitivity-20261209/quantile.json) · [逐种子核验结果](../../../runs/internal/str-cas-sensitivity-20261209/verified_sensitivity.csv) · [Graph 回收核验](../../../runs/kaggle_downloads/str_cas_sensitivity_20261209/graph_v1_sv380115987/recovery.json) · [Temporal 回收核验](../../../runs/kaggle_downloads/str_cas_sensitivity_20261209/temporal_v1_sv380116062/recovery.json)
