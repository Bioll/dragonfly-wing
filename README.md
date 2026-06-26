# 蜻蜓翅膀建模 (dragonfly wing modeling)

从真实标本照片逆向出**前翅真实翅脉拓扑**的几何，导出 DXF 供 SolidWorks/CATIA 建模。

## 流水线

```
真实标本照片 (00_reference)
  └─ 01_crop_forewing.py   裁出前翅                      -> 01_vectorize/forewing_crop.png
  └─ 03_clean_skeleton.py  去彩色标注/虫体/文字 + 二值化  -> 01_vectorize/skeleton_clean*.png
                           + 翅膜掩膜 + 骨架化(翅脉中心线)
  └─ 04_vectorize.py       骨架->图->剪枝->简化->多段线    -> 02_curves/vein_network.npz
  └─ 05_export_dxf.py      翻转Y + 缩放(mm) + 导出         -> 03_cad/forewing_veins.dxf
  └─ 06_build_stl.py       翅脉分级扫掠成管 + 翅膜薄片(网格) -> 03_cad/forewing.stl
  └─ 07_build_step.py      翅脉=圆柱链+关节球, 实体compound  -> 03_cad/forewing.step
  └─ 08_render.py          STL 着色渲染(matplotlib,无需GL)   -> 03_cad/render.png
  └─ 09_flap_anim.py       扇动动画(翅根拍打+俯仰+被动扭转)   -> 03_cad/flap.gif
  └─ 10_build_print.py     放大+加厚+布尔合并的可打印实体      -> 03_cad/forewing_print.stl
  └─ 11_topopt.py          2D面内拓扑优化(SIMP)               -> 04_topopt/topopt_result.png
  └─ 12_topopt_plate.py    板弯曲拓扑优化(ACM板单元,SIMP)      -> 04_topopt/topopt_plate_result.png
```

## 纯线条翅脉模型
- `03_cad/vein_lines.png` — 全是线的翅脉模型(黑线白底, 200dpi)
- `03_cad/forewing_veins.dxf` — 可编辑矢量线模型(CAD导入即此线稿)

## 拓扑优化 (04_topopt)
设计域=翅膀平面, 翅根固支, 分布载荷, 目标=最小柔度 s.t. 体积分数(SIMP密度法)。
- `11_topopt.py`: 2D面内(悬臂类比), 柔度↓~10倍, 布局呈类翅脉分叉桁架
- `12_topopt_plate.py`: **板弯曲**(ACM Kirchhoff板单元, 3自由度/节点 w/θx/θy,
  均布压力), 更贴合真实翅膀面外受弯 -> 翼梁/翼肋式布局
参数在脚本顶部: `volfrac/penal/rmin/nelx/nely`

## 网络清理 (04 内置)
- **去膜外残字**: 丢弃中点落在翅膜轮廓外的多段线
- **补断口**: 端点间距 2.5–7px 的真实断缝用连接线桥接(跳过重合交点)
- **连续翅缘**: 翅膜掩膜轮廓经 开/闭运算+简化 平滑成一条闭合环, 存入 npz 供下游统一使用

## 3D 打印件 (forewing_print.stl)
真实翅(47mm,膜0.04mm)太薄无法打印。打印版: 放大到**150mm**翼展,
翅脉加粗(主1.8/次1.2/横0.8mm直径)、翅膜加厚到0.6mm, **manifold 布尔合并成单一水密实体**。
- 151.8×41.6×1.8mm, 单一 watertight 实体, 树脂约 4.2 cm³
- 树脂/SLA 直接切片(Chitubox/Lychee)。参数在脚本顶部 `PRINT_SPAN/R_*/MEMBRANE_T`

## 扇动动画 (flap.gif)
蜻蜓翅是**刚性翅脉膜,无内部肌肉/关节,不像鸟翅折叠** (古翅类,连停歇都折不起来)。
所有驱动在**翅根**: 上下拍打(stroke,绕弦轴) + 俯仰羽化(pitch,绕展轴)。
动画再叠加**被动展向扭转**(翅尖比翅根多扭~22°,随拍打相位变化)模拟气动弹性变形。
左右一对前翅对称扇动。参数在脚本顶部: `STROKE_AMP/PITCH_AMP/TWIST_AMP/N_FRAMES`。

> STEP 翅脉用「逐段圆柱+关节球」拼成(makeCylinder/makeSphere), 而非 sweep——
> sweep(Frenet) 在直段/拐点数值发散会让管炸飞; 圆柱链零失败、快(0.1s)、包围盒正确。

## 3D 模型 (阶段 04)
- 翅脉按**翼展方向(x)跨度**分级 -> 管半径: 主脉 0.16 / 次脉 0.09 / 横脉 0.05 mm
- 翅膜 = 翅膜掩膜轮廓(消除11px膨胀) 拉伸成 0.04mm 薄片
- `forewing.stl` (网格, 可看/打印/进FEA), `forewing.step` (实体多体, SolidWorks/CATIA导入)
- 尺寸 ~47.7 × 12.6 × 0.32 mm

> 注：`02_skeletonize.py` 是 03 的早期版本，已被 03 取代，保留作参考。

## 参考图
- `00_reference/wing_structure.png` — 真实蜻蜓标本(前后翅,白底), Wikimedia Commons。
  本流水线用其**前翅**。
- `00_reference/anax_venation.jpg` — Ris(1921) Anax ephippiger 翅脉线描图(备选)。

## 运行
```bash
.venv/Scripts/python.exe scripts/01_crop_forewing.py
.venv/Scripts/python.exe scripts/03_clean_skeleton.py
.venv/Scripts/python.exe scripts/04_vectorize.py
.venv/Scripts/python.exe scripts/05_export_dxf.py
```

## 关键参数
- `03`: `LEFT_MASK_X`(虫体掩膜), `TEXT_BOXES`(文字框), `DILATE_PX`(翅膜掩膜膨胀),
  自适应阈值 `blockSize/C`, `closing(disk(2))`(桥接断脉)
- `04`: `MIN_COMP_LEN`(丢弃小连通分量), `SPUR_LEN`(剪短刺), `SIMPLIFY`(DP简化容差)
- `05`: `TARGET_LEN_MM`(前翅目标长度, 当前 47mm)

## 当前结果
- 前翅 ~47 × 12.4 mm, 2035 条多段线, ~4500 顶点
- `03_cad/forewing_veins.dxf` (R2010, 单位mm, 图层 VEINS)
- 残留: 翅尖外极小 "R"/"R3" 标注碎片, CAD 内可手动删除

## 下一步 (CAD, 阶段 03→04)
1. SolidWorks 导入 DXF 为草图(XY平面), 删除翅尖残字
2. 翅脉分级给截面: 主纵脉(C/Sc/R/M/Cu/A) 粗, 横脉细 -> 沿样条扫掠成 3D 翅脉
3. 翅室间补曲面(膜), 设薄壳厚度
4. (可选) 转入 FEA: 翅脉按梁/桁架, 膜按壳; 做静力/模态/疲劳-相场裂纹
