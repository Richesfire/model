extends SceneTree
## 《锋镝》原创裸岩，沙漠蝗虫牛闪闪。离线转换 Blender 导出的坐标、顺时针索引和顶点遮蔽。
## godot --headless --path game --script res://tools/bake_outcrops.gd -- <outcrops.json> <输出目录>
const IDS := {
	"granite_crown":"uid://diuwd75w64t17",
	"granite_split":"uid://du71wvd0v8yc",
	"fault_fin":"uid://vwcwprddmyos",
	"fault_wedge":"uid://7qitgf4ufbu5",
	"shale_shelf":"uid://ccamdw01tg7uq",
	"shale_dip":"uid://kpu1ttc5rhfo",
	"talus_chips":"uid://cug07w16k8oq0",
	"bank_pebbles":"uid://cwvsrddw4bg62",
}


func _build(src: Dictionary, slot: int) -> ArrayMesh:
	var label: String = IDS.keys()[slot]
	if src.get("name")!=label or src.get("solid")!=(slot<6):
		return null
	var vertices = src.get("vertices")
	var indices = src.get("indices")
	if not vertices is Array or not indices is Array or vertices.is_empty() or indices.is_empty() or indices.size()%3!=0:
		return null
	var vs := PackedVector3Array()
	var ns := PackedVector3Array()
	var colors := PackedColorArray()
	var ids := PackedInt32Array()
	for row in vertices:
		if not row is Array or row.size()!=9:
			return null
		for x in row:
			if typeof(x) not in [TYPE_INT,TYPE_FLOAT] or not is_finite(float(x)):
				return null
		var normal := Vector3(row[3],row[4],row[5])
		if absf(normal.length_squared()-1.0)>0.001:
			return null
		for ch in range(6,9):
			if row[ch]<0.0 or row[ch]>1.0:
				return null
		vs.append(Vector3(row[0],row[1],row[2]))
		ns.append(normal)
		colors.append(Color(row[6],row[7],row[8]))
	for v in indices:
		if typeof(v) not in [TYPE_INT,TYPE_FLOAT] or v<0 or v>=vs.size() or v!=int(v):
			return null
		ids.append(int(v))
	for n in range(0,ids.size(),3):
		var a := vs[ids[n]]
		var cross := (vs[ids[n+2]]-a).cross(vs[ids[n+1]]-a)
		if cross.length_squared()<1.0e-14 or cross.dot(ns[ids[n]]+ns[ids[n+1]]+ns[ids[n+2]])<=0.0:
			return null
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vs
	arrays[Mesh.ARRAY_NORMAL] = ns
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_INDEX] = ids
	var mesh := ArrayMesh.new()
	mesh.resource_name = label
	mesh.resource_scene_unique_id = label
	mesh.set_meta("author","沙漠蝗虫牛闪闪")
	mesh.set_meta("solid",slot<6)
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arrays)
	return mesh


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size()<2 or not FileAccess.file_exists(args[0]):
		printerr("用法：-- <outcrops.json> <输出目录>")
		quit(2)
		return
	var data = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	if not data is Dictionary or data.get("schema")!=1 or not data.get("meshes") is Array or data.meshes.size()!=IDS.size():
		printerr("需要版本 1 的八组裸岩数据。")
		quit(2)
		return
	var meshes: Array[ArrayMesh] = []
	for i in IDS.size():
		var source = data.meshes[i]
		var mesh := _build(source,i) if source is Dictionary else null
		if not mesh:
			printerr("网格、三角面或法线格式异常：",IDS.keys()[i])
			quit(2)
			return
		meshes.append(mesh)
	var dir := ProjectSettings.globalize_path(args[1])
	if DirAccess.make_dir_recursive_absolute(dir)!=OK:
		printerr("无法建立目录：",dir)
		quit(3)
		return
	for mesh in meshes:
		var path := ProjectSettings.localize_path(dir.path_join(mesh.resource_name+".res").replace("\\","/"))
		var uid := ResourceUID.text_to_id(IDS[mesh.resource_name])
		if ResourceSaver.save(mesh,path,ResourceSaver.FLAG_COMPRESS)!=OK or ResourceSaver.set_uid(path,uid)!=OK:
			printerr("无法写入：",path)
			quit(3)
			return
		var check := ResourceLoader.load(path,"ArrayMesh",ResourceLoader.CACHE_MODE_IGNORE) as ArrayMesh
		if check==null or check.surface_get_arrays(0)!=mesh.surface_get_arrays(0) or check.get_meta("solid")!=mesh.get_meta("solid"):
			printerr("重读资源与导出数据不一致：",path)
			quit(4)
			return
		print("[裸岩] ",mesh.resource_name,"  ",mesh.get_faces().size()/3," 面")
	quit()
