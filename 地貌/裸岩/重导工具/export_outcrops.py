"""锋镝世界地貌 · 裸岩导出，作者 沙漠蝗虫牛闪闪。
在 Blender 中读取现有网格。导出时应用可见修改器，烘焙遮蔽和小折面的平滑法线。
命令示例见上一级目录的使用说明。脚本不修改或重新保存 .blend。
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

PREFIX = ("granite_crown", "granite_split", "fault_fin", "fault_wedge",
          "shale_shelf", "shale_dip", "talus_chips", "bank_pebbles")


def gd(v):
    """Blender 的 Z 向上变为 Godot 的 Y 向上。"""
    return tuple(round(a, 6) for a in (v.x, v.z, -v.y))


def shade(point, normal, tree):
    # 每顶点 32 条余弦加权的半球采样。遮蔽只做一次，运行时读取颜色通道。
    east = normal.orthogonal().normalized()
    north = normal.cross(east).normalized()
    p = point + normal * .002
    blocked = 0.0
    for i in range(32):
        u = (i + .5) / 32.0
        a = i * 2.399963229728653
        ray = (east * math.cos(a) + north * math.sin(a)) * math.sqrt(u) + normal * math.sqrt(1 - u)
        hit = tree.ray_cast(p, ray, .82)
        if hit[0] is not None:
            blocked += 1.0 - min(1.0, hit[3] / .82)
    return max(.20, 1.0 - 1.16 * blocked / 32.0)


def export_group(root, index, graph):
    points, faces, normals, tones, softness = [], [], [], [], []
    links = []
    to_group = root.matrix_world.inverted()
    for src in sorted(root.children_recursive, key=lambda obj: obj.name):
        if src.type != 'MESH' or src.hide_render:
            continue
        evaluated = src.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            transform = to_group @ evaluated.matrix_world
            invert = transform.to_3x3().determinant() < 0.0
            base = len(points)
            points.extend(transform @ v.co for v in mesh.vertices)
            links.extend([] for _ in mesh.vertices)
            mesh.calc_loop_triangles()
            for tri in mesh.loop_triangles:
                ids = [base + i for i in tri.vertices]
                if invert:
                    ids.reverse()
                a, b, c = (points[i] for i in ids)
                n = (b - a).cross(c - a)
                if n.length_squared < 1.0e-12:
                    raise ValueError(f"{src.name} 含退化三角形，请在 Blender 合并重复点后重试。")
                for v in ids:
                    links[v].append(len(faces))
                faces.append(ids)
                normals.append(n.normalized())
                tones.append(min(1.0, max(0.0, float(src.get('tone', .5)))))
                softness.append(min(1.0, max(0.0, float(src.get('softness', .45)))))
        finally:
            evaluated.to_mesh_clear()
    if not faces:
        raise ValueError(f"组 {index} 没有可导出的网格。")
    edges = Counter((gd(points[ids[k]]), gd(points[ids[(k + 1) % 3]])) for ids in faces for k in range(3))
    if any(count != 1 or edges[y, x] != 1 for (x, y), count in edges.items()):
        raise ValueError(f"组 {index} 有未封闭、共边重复或翻面的网格。")
    volume = sum(points[a].dot(points[b].cross(points[c])) for a, b, c in faces) / 6.0
    if volume <= 0.00001:
        raise ValueError(f"组 {index} 的面朝里，请全选网格重算法线。")
    tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
    # 同一大平面的多个三角形只计一次，避免编辑三角剖分就改变棱边明暗。
    around = [[Vector(t) for t in sorted({tuple(round(c, 4) for c in normals[f]) for f in group})] for group in links]
    ao = []
    for v, neighbours in enumerate(around):
        avg = sum(neighbours, Vector((0, 0, 0))).normalized()
        ao.append(shade(points[v], avg, tree) if avg.length_squared > .5 else 1.0)
    packed, ids, lut = [], [], {}
    for face_no, face in enumerate(faces):
        n = normals[face_no]
        soft = softness[face_no]
        # 坐标系变换保持手性，Godot 正面按顺时针绕序读取。
        for v in (face[0], face[2], face[1]):
            m = n.copy()
            for q in around[v]:
                w = min(1.0, max(0.0, (q.dot(n) - (.72 - .82 * soft)) / .36))
                m += q * w * soft * 1.8
            m.normalize()
            corner = sum(1.0 - max(.0, n.dot(q)) for q in around[v]) / len(around[v])
            row = (*gd(points[v]), *gd(m), round(ao[v], 4), round(tones[face_no], 4), round(min(1.0, corner), 4))
            if row not in lut:
                lut[row] = len(packed)
                packed.append(row)
            ids.append(lut[row])
    print(f"{index:02d} {PREFIX[index]:16s}  {len(faces)} 面  {len(packed)} 顶点  体积 {volume:.3f}")
    return dict(name=PREFIX[index], vertices=packed, indices=ids, solid=index < 6)


def run():
    args = sys.argv[sys.argv.index('--') + 1:]
    if len(args) != 2:
        raise SystemExit("需要 .blend 源文件和 JSON 输出路径。")
    source, target = map(Path, args)
    bpy.ops.wm.open_mainfile(filepath=str(source.resolve()), load_ui=False, use_scripts=False)
    roots = [obj for obj in bpy.context.scene.objects if obj.type == 'EMPTY' and 'fd_variant' in obj]
    roots.sort(key=lambda obj: int(obj['fd_variant']))
    if [int(obj['fd_variant']) for obj in roots] != list(range(len(PREFIX))):
        raise ValueError("请保留八个不同编号的组原点 0 至 7。")
    graph = bpy.context.evaluated_depsgraph_get()
    shapes = [export_group(obj, i, graph) for i, obj in enumerate(roots)]
    result = dict(schema=1, project='锋镝', author='沙漠蝗虫牛闪闪', meshes=shapes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    run()

