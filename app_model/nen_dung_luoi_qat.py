"""
Nén 4 bit ĐÚNG LƯỚI mà QAT đã học, cho file ONNX triển khai.

Vấn đề: QAT (vislim/luong_tu.py) học với lưới bất đối xứng khối 32: x̂ = q·d + min, d = (max−min)/15, q ∈ [0, 15]
(điểm 0 là SỐ THỰC). Bộ nén có sẵn của ONNX Runtime làm tròn điểm 0 về SỐ NGUYÊN, nên trọng số bị lệch khỏi lưới đã học
(đo được: WER file thật 12,14 so với 11,69 của mô phỏng, 180 câu).
Giải pháp: tự dựng toán tử MatMulNBits với zero_points kiểu số thực: x̂ = (q − z)·d với z = −min/d  ⇔  q·d + min.

    python nen_dung_luoi_qat.py <thư mục fp32> <thư mục ra> [--chua /MatMul_32]
"""
import argparse
import os

import numpy as np
import onnx
from onnx import helper, numpy_helper

ap = argparse.ArgumentParser()
ap.add_argument('vao')
ap.add_argument('ra')
ap.add_argument('--chua', default='/MatMul_32', help='tên node MatMul giữ số thực (phẩy), mặc định phép nhân logits của decoder')
ap.add_argument('--khoi', type=int, default=32)
a = ap.parse_args()
os.makedirs(a.ra, exist_ok=True)
CHUA = {x for x in a.chua.split(',') if x}
K_KHOI = a.khoi


def nen_mot(B):
    """B [K, N] (float32) -> (blob uint8 [N, nb, K_KHOI/2], scales [N*nb], zp [N*nb]) đúng lưới QAT."""
    K, N = B.shape
    nb = K // K_KHOI
    x = B.T.reshape(N, nb, K_KHOI).astype(np.float32)          # theo cột (đầu ra), khối dọc trục K
    lo, hi = x.min(-1, keepdims=True), x.max(-1, keepdims=True)
    d = (hi - lo) / 15.0
    d = np.where(d == 0, 1.0, d).astype(np.float32)
    q = np.clip(np.round((x - lo) / d), 0, 15).astype(np.uint8)
    blob = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)   # phần tử chẵn ở 4 bit thấp
    z = (-lo / d).astype(np.float32)
    return blob, d.reshape(-1), z.reshape(-1)


def xu_ly(f_vao, f_ra):
    m = onnx.load(f_vao)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    moi_node, bo_init, them_init, dem = [], set(), [], 0
    for n in g.node:
        if n.op_type == 'MatMul' and n.name not in CHUA and n.input[1] in inits:
            B = numpy_helper.to_array(inits[n.input[1]])
            if B.ndim == 2 and B.shape[0] % K_KHOI == 0:
                K, N = B.shape
                blob, sc, zp = nen_mot(B)
                p = n.input[1]
                them_init += [numpy_helper.from_array(blob, p + '_q4'), numpy_helper.from_array(sc, p + '_scale'),
                              numpy_helper.from_array(zp, p + '_zp')]
                bo_init.add(p)
                moi_node.append(helper.make_node('MatMulNBits', [n.input[0], p + '_q4', p + '_scale', p + '_zp'], list(n.output),
                                                 name=n.name + '_Q4', domain='com.microsoft', K=K, N=N, bits=4,
                                                 block_size=K_KHOI, accuracy_level=4))
                dem += 1
                continue
        moi_node.append(n)
    # chỉ bỏ initializer không còn ai dùng
    con_dung = {x for nd in moi_node for x in nd.input}
    giu = [i for i in g.initializer if not (i.name in bo_init and i.name not in con_dung)]
    del g.node[:]
    g.node.extend(moi_node)
    del g.initializer[:]
    g.initializer.extend(giu + them_init)
    if not any(o.domain == 'com.microsoft' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.microsoft', 1))
    onnx.save(m, f_ra)
    print(f'{os.path.basename(f_ra)}: {dem} MatMul -> MatMulNBits 4 bit (zp số thực) · {os.path.getsize(f_ra) / 1e6:.1f} MB')


for f in ['encoder', 'decoder']:
    xu_ly(f'{a.vao}/{f}.onnx', f'{a.ra}/{f}.onnx')
# metadata + cấu hình app
src = onnx.load(f'{a.vao}/encoder.onnx', load_external_data=False)
dst = onnx.load(f'{a.ra}/encoder.onnx')
del dst.metadata_props[:]
dst.metadata_props.extend(src.metadata_props)
onnx.save(dst, f'{a.ra}/encoder.onnx')
for f in ['app_config.json', 'tokens.txt', 'byte_map.json']:
    if os.path.exists(f'{a.vao}/{f}'):
        open(f'{a.ra}/{f}', 'wb').write(open(f'{a.vao}/{f}', 'rb').read())
