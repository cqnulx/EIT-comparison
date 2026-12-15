# 二维 EIT 重建算法

在 Python 3.10 或更高版本的环境中运行。神经网络会自动选择 CUDA 或 CPU。

```bash
python -m pip install -r requirements.txt
python run_all.py
```

直接运行会生成一个圆形和一个方形低电导率目标，在细网格上仿真电压，再用另一套网格重建。12 种方法共用同一帧目标电压和空场电压。程序按下表顺序将结果写入 `results/example/`。运行入口无需命令行参数。

| 序号 | 方法 | 源码 |
| --- | --- | --- |
| 00 | Truth（参考场） | [inputs.py](eit/inputs.py) |
| 01 | NOSER | [noser](eit/noser.py) |
| 02 | DeepEIT | [deepeit](eit/deepeit.py) |
| 03 | NASDIP | [nasdip](eit/nasdip.py) |
| 04 | FFP | [ffp](eit/ffp.py) |
| 05 | GLSL | [glsl](eit/glsl.py) |
| 06 | GAT | [gat](eit/gat.py) |
| 07 | MR-EIT | [mr_eit](eit/mr_eit.py) |
| 08 | R-SIP | [rsip](eit/rsip.py) |
| 09 | SULEIT | [suleit](eit/suleit/__init__.py) |
| 10 | GREIT | [greit](eit/greit.py) |
| 11 | TV-PDIPM | [tv_pdipm](eit/tv_pdipm.py) |
| 12 | IAS | [ias](eit/ias.py) |

## 单独运行一个算法

每个模块提供 `reconstruct(frame)`。例如在项目根目录运行以下代码即可得到 NOSER 的采样坐标与电导率。

```python
from eit import noser
from eit.inputs import example

frame, _ = example()
result = noser.reconstruct(frame)
xy, sigma = result["xy"], result["conductivity"]
```

批量运行时，NASDIP 使用同一帧的 NOSER 结果筛选网络结构。单独调用 NASDIP 时会自动计算该参考场。FFP 使用傅里叶特征编码，GAT 在三角形网格边上计算图注意力。这三种方法都输出网格节点上的电导率。

## 使用已有仿真数据

将每个案例的 `simulation_input.npz` 或 `data.npz` 放进 `inputs/<案例名>/`，再运行同一个入口。若两种文件都存在，优先读取前者。支持居中圆域、16 个等距电极，电极从顶部沿顺时针编号，电流与测量模式均需包含相邻电极对。三角形顶点按逆时针排列，所有索引从零开始。

| 数据 | simulation_input.npz | data.npz |
| --- | --- | --- |
| 物理坐标、单位圆坐标、半径 | fem_nodes_cm、nodes、radius_cm | nodes、unit、R |
| 三角形、电极边、接触阻抗 | triangles、electrode_edges、contacts | tri、el、z |
| 电流模式、测量模式 | current_pattern、measurement_pattern | C、M |
| 目标电压、空场电压 | observed_voltage_difference、background_voltage_difference | V、Vref |
| 背景电导率、下限、上限 | background_sigma、floor、ceil | bg、floor、ceil |

每个电压矩阵的行对应激励，列对应测量。绝对成像方法使用目标电压减空场电压，再加重建网格上的背景电压。差分方法从原始电压计算差分或相对变化。SULEIT 选取 208 个相邻驱动读数，从随机初始化开始，用单独仿真的电压训练网络，按验证集电压损失选取模型，再进行 64×64 非线性细化。训练过程在内存中完成。

如需一并导出参考场，将 `ground_truth_fine_5833.npz` 或 `truth.npz` 放在相应案例目录。参考场单独保存，重建函数只接收 `frame`。

## 读取结果

每个 `results/<案例名>/<序号>_<方法>.npz` 包含 `xy`（N×2 采样坐标）、`conductivity`（N 个电导率值）和 `sampling`（node、element 或 pixel）。有限元结果还包含 `nodes` 和 `triangles`。各算法保留原始采样位置，跨方法逐点比较时应先插值到相同坐标。
