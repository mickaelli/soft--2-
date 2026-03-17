import sys
import xml.etree.ElementTree as ET

def parse_floats(s):
    return [float(x) for x in s.strip().split()]

def fmt_floats(arr):
    # 保留足够精度，避免缩放后精度损失
    return " ".join(f"{x:.10g}" for x in arr)

def scale_attr_xyz(elem, attr, k):
    v = elem.get(attr)
    if v is None:
        return
    nums = parse_floats(v)
    if len(nums) == 3:
        nums = [x * k for x in nums]
        elem.set(attr, fmt_floats(nums))

def scale_attr_float(elem, attr, k):
    v = elem.get(attr)
    if v is None:
        return
    try:
        elem.set(attr, f"{float(v) * k:.10g}")
    except ValueError:
        pass

def scale_mesh(elem, k):
    # <mesh filename="..." scale="sx sy sz"/>
    sc = elem.get("scale")
    if sc is None:
        elem.set("scale", fmt_floats([k, k, k]))
    else:
        nums = parse_floats(sc)
        if len(nums) == 3:
            nums = [x * k for x in nums]
            elem.set("scale", fmt_floats(nums))

def main():
    if len(sys.argv) < 4:
        print("Usage: python scale_urdf.py input.urdf output.urdf scale_factor")
        sys.exit(1)

    in_path, out_path, k = sys.argv[1], sys.argv[2], float(sys.argv[3])

    tree = ET.parse(in_path)
    root = tree.getroot()

    # 1) scale all <origin xyz="...">
    for origin in root.iter("origin"):
        scale_attr_xyz(origin, "xyz", k)
        # rpy 不缩放

    # 2) scale geometry primitives
    for box in root.iter("box"):
        scale_attr_xyz(box, "size", k)

    for cyl in root.iter("cylinder"):
        scale_attr_float(cyl, "radius", k)
        # URDF cylinder 用 length，不是 height
        scale_attr_float(cyl, "length", k)

    for sph in root.iter("sphere"):
        scale_attr_float(sph, "radius", k)

    # 3) scale meshes
    for mesh in root.iter("mesh"):
        scale_mesh(mesh, k)

    # 4) scale prismatic joint limits (meters)
    for joint in root.iter("joint"):
        if joint.get("type") == "prismatic":
            limit = joint.find("limit")
            if limit is not None:
                scale_attr_float(limit, "lower", k)
                scale_attr_float(limit, "upper", k)

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Saved scaled URDF to: {out_path}")

if __name__ == "__main__":
    main()
