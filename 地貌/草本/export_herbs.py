"""把当前 .blend 中的草本编辑网格交给 Godot。只读取模型，不保存或重建 .blend。"""
import bpy, json, math, sys
from mathutils import Vector
from pathlib import Path


def xyz(v):
    return [round(c, 6) for c in (v.x, v.z, -v.y)]


def export_object(obj, deps):
    ev = obj.evaluated_get(deps)
    m = ev.to_mesh()
    try:
        mat = ev.matrix_world.to_3x3()
        if abs(mat.determinant()) < 1e-8:
            raise ValueError(obj.name + ' 的某轴缩放为零')
        nm = mat.inverted().transposed()
        coords = [mat @ v.co for v in m.vertices]
        top = max(p.z for p in coords)
        if top < .025 or min(p.z for p in coords) > .04:
            raise ValueError(obj.name + ' 的根盘离开地面或高度不足')
        uv = m.uv_layers.active
        m.calc_loop_triangles()
        positions, normals, uvs, colors, indices, lookup = [], [], [], [], [], {}
        for tri in m.loop_triangles:
            if tri.area < 1e-10:
                continue
            slot = ev.material_slots[tri.material_index].material
            color = [round(min(1., max(0., v)), 5) for v in slot.diffuse_color[:3]]
            if not all(math.isfinite(x) for x in color):
                raise ValueError(obj.name + ' 材质颜色无效')
            # Godot 的正面为顺时针。负缩放已翻转绕序。
            loops = tuple(tri.loops)
            for n in (loops if mat.determinant() < 0 else loops[::-1]):
                i = m.loops[n].vertex_index
                u = round(uv.data[n].uv.x, 5) if uv else .5
                key = (i, tri.material_index, u)
                if key not in lookup:
                    lookup[key] = len(lookup)
                    positions.extend(xyz(coords[i]))
                    normals.extend(xyz((nm @ m.vertices[i].normal).normalized()))
                    uvs.extend([u, round(max(0., coords[i].z / top), 5)])
                    colors.extend(color)
                indices.append(lookup[key])
        if not indices:
            raise ValueError(obj.name + ' 没有有效三角形')
        print(obj.name, len(lookup), 'vertices', len(indices)//3, 'triangles')
        return dict(id=int(obj['fd_species']), name=obj.name, p=positions, n=normals, uv=uvs, c=colors, i=indices)
    finally:
        ev.to_mesh_clear()



def distant(row):
    """从每片叶的连通域保留顶点与根盘。独立茎、花冠和穗尖保持原位置。"""
    p, n, uv, col, ix = row['p'], row['n'], row['uv'], row['c'], row['i']
    total = len(p)//3
    parent = list(range(total))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(0, len(ix), 3):
        a,b,c = ix[i:i+3]
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    groups = {}
    for i in range(0, len(ix), 3):
        groups.setdefault(root(ix[i]), []).extend(ix[i:i+3])
    def point(i):
        return Vector(p[i*3:i*3+3])
    low = {k:[] for k in ['p','n','uv','c','i']}
    low.update(id=row['id']+8, name=row['name']+' · 中景')
    def vertex(idx, pos=None):
        low['p'].extend(p[idx*3:idx*3+3] if pos is None else [round(x,6) for x in pos])
        low['n'].extend(n[idx*3:idx*3+3])
        low['uv'].extend(uv[idx*2:idx*2+2])
        low['c'].extend(col[idx*3:idx*3+3])
        return len(low['p'])//3-1
    for j, faces in enumerate(groups.values()):
        ids = sorted(set(faces),key=lambda i:point(i).y)
        mid = [i for i in ids if abs(uv[2*i]-.5)<.02]
        if len(ids) in (5,7) and len(mid)==1:
            # Blender 的原始叶条是两排或三排叶缘，取最低的一对和叶尖。
            others = [i for i in ids if i != mid[0]]
            a, b = others[:2]
            extent = (point(a)-point(b))*.48
            left, right = point(a)+extent,point(b)-extent
            low['i'].extend([vertex(a,left),vertex(b,right),vertex(mid[0])])
        elif len(ids)==3 and row['id']!=3 and j%2==0:
            continue
        elif len(ids)==4 and len(mid)==2:
            a, b = [i for i in ids if i not in mid]
            low['i'].extend([vertex(a),vertex(b),vertex(mid[-1])])
        else:
            local={i:vertex(i) for i in ids}
            low['i'].extend(local[i] for i in faces)
    return low

if __name__ == '__main__':
    dest = Path(sys.argv[sys.argv.index('--') + 1])
    deps = bpy.context.evaluated_depsgraph_get()
    plants = [export_object(o, deps) for o in bpy.context.scene.objects if o.type == 'MESH' and 'fd_species' in o]
    plants.sort(key=lambda p:p['id'])
    if [x['id'] for x in plants] != list(range(5)):
        raise ValueError('需要五个 fd_species 分别为 0 至 4 的草本物体。')
    plants += [distant(row) for row in plants]
    dest.write_text(json.dumps(plants, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')

