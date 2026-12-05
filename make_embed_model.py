# ============================================================
# make_embed_model.py ： 「再検知ジェスチャーの学習」に使う特徴抽出モデルを作るスクリプト
#
# 使い方
#   (1) yolov8n-cls.onnx（ImageNet で学習済みの分類モデル）を用意する
#         https://github.com/ultralytics/assets/releases  の yolov8n-cls.pt を
#         python -c "from ultralytics import YOLO; YOLO('yolov8n-cls.pt').export(format='onnx', imgsz=224)"
#         で変換してもよい（または、公開されている yolov8n-cls.onnx をそのまま使う）
#   (2) python tools/make_embed_model.py yolov8n-cls.onnx model/embed.onnx
#
# やること
#   分類モデルの「最後の分類部分（Gemm と Softmax）」を取り除いて、
#   画像を 1280 個の数字（特徴ベクトル）にするモデルに作り変える。入力も 224x224 にする。
# ============================================================
import sys
import onnx

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)

# ※ 最後の Gemm / Softmax を取り除く
keep = [n for n in m.graph.node if n.op_type not in ("Gemm", "Softmax")]
del m.graph.node[:]
m.graph.node.extend(keep)

# ※ 出力を「Flatten の結果（1280個の数字）」にする
flat = [n for n in m.graph.node if n.op_type == "Flatten"][-1].output[0]
del m.graph.output[:]
out = onnx.helper.make_tensor_value_info(flat, onnx.TensorProto.FLOAT, [1, 1280])
m.graph.output.extend([out])

# ※ 入力の大きさを 224x224 に（軽くするため）
dims = m.graph.input[0].type.tensor_type.shape.dim
dims[2].dim_value = 224
dims[3].dim_value = 224

# ※ 途中の大きさのメモは消す（入力サイズを変えたため）
del m.graph.value_info[:]

# ※ 使われなくなった重みを消す
used = {i for n in m.graph.node for i in n.input}
keep_init = [t for t in m.graph.initializer if t.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(keep_init)

onnx.checker.check_model(m)
onnx.save(m, dst)
print("保存しました:", dst)
