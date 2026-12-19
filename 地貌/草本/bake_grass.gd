extends SceneTree
## 把 Blender 导出的五种草本打包为一个可共享的网格库。
## godot --headless --script bake_grass.gd -- 输入.json 输出.res


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 2 or not args[1].ends_with(".res") or not FileAccess.file_exists(args[0]):
		quit(2)
		return
	var plants: Variant = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	if not plants is Array or plants.size() != 10:
		quit(2)
		return
	var lib := MeshLibrary.new()
	lib.resource_name = "锋镝 · 近景草本"
	lib.set_meta("author","沙漠蝗虫牛闪闪")
	for row: Dictionary in plants:
		var id := int(row.id)
		if (id%8) >= 5 or id < 0 or id > 12 or lib.get_item_list().has(id):
			quit(2)
			return
		var mesh := _build(row)
		if mesh == null:
			quit(2)
			return
		lib.create_item(id)
		lib.set_item_name(id,row.name)
		lib.set_item_mesh(id,mesh)
		print(id," ",row.name," ",mesh.get_aabb().size," ",row.i.size()/3," tris")
	quit(ResourceSaver.save(lib,args[1],ResourceSaver.FLAG_COMPRESS))


func _build(row: Dictionary) -> ArrayMesh:
	var count := floori(row.p.size()/3.0)
	if count == 0 or row.p.size()!=3*count or row.n.size()!=3*count or row.c.size()!=3*count or row.uv.size()!=2*count:
		return null
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var hues := PackedColorArray()
	var uv := PackedVector2Array()
	var ids := PackedInt32Array(row.i)
	for i in count:
		var k := 3*i
		verts.append(Vector3(row.p[k],row.p[k+1],row.p[k+2]))
		normals.append(Vector3(row.n[k],row.n[k+1],row.n[k+2]).normalized())
		hues.append(Color(row.c[k],row.c[k+1],row.c[k+2]))
		uv.append(Vector2(row.uv[2*i],row.uv[2*i+1]))
	for i in ids:
		if i < 0 or i >= count:
			return null
	if ids.size()%3 != 0 or ids.size() < 3:
		return null
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = verts
	a[Mesh.ARRAY_NORMAL] = normals
	a[Mesh.ARRAY_TEX_UV] = uv
	a[Mesh.ARRAY_COLOR] = hues
	a[Mesh.ARRAY_INDEX] = ids
	var mesh := ArrayMesh.new()
	mesh.resource_name = row.name
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,a)
	return mesh

