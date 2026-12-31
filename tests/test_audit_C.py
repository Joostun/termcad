"""Lane C (3MF) audit items: 3b component expansion cap."""
import time

import pytest

from termcad.loaders import threemf
from termcad.types import LoadError
from tests.test_mesh import mesh, model, write_3mf


# ---------------------------------------------------------------- 3b: component copies cap

def _wide_empty_tree(levels, width, empty_mesh=True):
    """Object 1 is empty; each level above holds `width` copies of the one below: width**levels copies."""
    empty = "<mesh><vertices/><triangles/></mesh>" if empty_mesh else ""
    objs = [f'<object id="1" type="model">{empty}</object>', f'<object id="99" type="model">{mesh()}</object>']
    for i in range(2, levels + 2):
        objs.append(f'<object id="{i}" type="model"><components>'
                    + f'<component objectid="{i - 1}"/>' * width + "</components></object>")
    return ("<resources>" + "".join(objs) + "</resources>"
            f'<build><item objectid="{levels + 1}"/><item objectid="99"/></build>')


@pytest.mark.parametrize("empty_mesh", [True, False])
def test_wide_tree_of_empty_objects_is_refused_fast(tmp_path, empty_mesh):
    p = write_3mf(tmp_path / "wide.3mf", {"3D/3dmodel.model": model(_wide_empty_tree(30, 2, empty_mesh))})
    assert p.stat().st_size < 4096                        # tiny file, 2**30 (> 1e9) expansions
    t = time.perf_counter()
    with pytest.raises(LoadError, match=r"too many component copies \(2,147,483,\d+; termcad opens up to 100,000\)"):
        threemf.load(p)
    assert time.perf_counter() - t < 0.5


def test_copies_cap_boundary_and_existing_caps(tmp_path):
    # 2**16 - 1 placements + the triangle object = 65,536: under the cap, loads (only the real triangles are drawn)
    ok = write_3mf(tmp_path / "ok.3mf", {"3D/3dmodel.model": model(_wide_empty_tree(15, 2))})
    assert len(threemf.load(ok).tris) == 2
    over = write_3mf(tmp_path / "over.3mf", {"3D/3dmodel.model": model(_wide_empty_tree(16, 2))})
    with pytest.raises(LoadError, match="too many component copies"):
        threemf.load(over)
    cyc = ('<resources><object id="1" type="model"><components><component objectid="2"/></components></object>'
           '<object id="2" type="model"><components><component objectid="1"/></components></object></resources>'
           '<build><item objectid="1"/></build>')
    with pytest.raises(LoadError, match="component cycle"):
        threemf.load(write_3mf(tmp_path / "cyc.3mf", {"3D/3dmodel.model": model(cyc)}))
