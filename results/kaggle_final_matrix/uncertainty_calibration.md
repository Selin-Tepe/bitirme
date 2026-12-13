# Belirsizlik haritası kalibrasyonu (GSVS17 artıkları)

z = (model − gözlem, ortalama çıkarılmış) / σ. Kapsama: |z|<1 beklenen ≈ 0,68; |z|<2 beklenen ≈ 0,95.

| koşu | σ bileşeni | σ medyan (cm) | artık STD (cm) | std(z) | kapsama 1σ | kapsama 2σ | ρ(|artık|, σ) |
|---|---|---|---|---|---|---|---|
| PINN_A_nall_s0_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.17 | 0.59 | 0.92 | 1.00 | +0.00 |
| PINN_A_nall_s0_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.17 | 1.97 | 0.41 | 0.68 | +0.01 |
| PINN_A_nall_s1_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.19 | 0.60 | 0.92 | 1.00 | -0.01 |
| PINN_A_nall_s1_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.19 | 2.00 | 0.41 | 0.68 | +0.00 |
| PINN_A_nall_s2_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.19 | 0.60 | 0.92 | 1.00 | +0.00 |
| PINN_A_nall_s2_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.19 | 1.99 | 0.41 | 0.68 | +0.02 |
| PINN_A_nall_s3_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.19 | 0.60 | 0.92 | 1.00 | -0.01 |
| PINN_A_nall_s3_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.19 | 2.00 | 0.41 | 0.68 | -0.00 |
| PINN_A_nall_s4_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.20 | 0.60 | 0.91 | 1.00 | -0.02 |
| PINN_A_nall_s4_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.20 | 2.01 | 0.41 | 0.67 | -0.00 |
| PINN_A_nall_s5_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.22 | 0.61 | 0.90 | 1.00 | -0.00 |
| PINN_A_nall_s5_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.22 | 2.02 | 0.40 | 0.67 | +0.01 |
| PINN_A_nall_s6_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.23 | 0.61 | 0.91 | 1.00 | -0.01 |
| PINN_A_nall_s6_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.23 | 2.03 | 0.40 | 0.67 | -0.00 |
| PINN_A_nall_s7_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.21 | 0.60 | 0.91 | 1.00 | -0.02 |
| PINN_A_nall_s7_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.21 | 2.02 | 0.41 | 0.68 | -0.01 |
| PINN_A_nall_s8_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.22 | 0.60 | 0.89 | 1.00 | -0.03 |
| PINN_A_nall_s8_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.22 | 2.03 | 0.41 | 0.67 | -0.02 |
| PINN_A_nall_s9_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | s_total | 3.65 | 2.19 | 0.60 | 0.91 | 1.00 | -0.01 |
| PINN_A_nall_s9_wl1000_lr0.001_b1.5_wT1_lf1_bias2 | hypot(net, rtm) | 1.19 | 2.19 | 1.99 | 0.41 | 0.68 | +0.01 |

Yorum için: std(z) < 1 ve kapsama beklenenin üstündeyse σ ihtiyatlıdır (referans formal hatası bölge için küresel ortalama); ρ yüksekse haritanın *mekânsal deseni* anlamlıdır.
