import pytest

import edt
import numpy as np
from osteoid import Skeleton

import kimimaro.intake
import kimimaro.post
import kimimaro.skeletontricks
from kimimaro.utility import moving_average, cross_sectional_area

@pytest.fixture
def connectomics_data():
  import os
  import crackle
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  return crackle.load(os.path.join(root, "benchmarks", "connectomics.npy.ckl.gz"))

def test_empty_image():
  labels = np.zeros( (256, 256, 256), dtype=bool)  
  skels = kimimaro.skeletonize(labels, fix_borders=True)

  assert len(skels) == 0

def test_very_sparse_image():
  labels = np.zeros( (64, 64, 64), dtype=bool)  
  labels[5,5,5] = True
  labels[6,5,5] = True
  labels[20,20,20] = True 
  skels = kimimaro.skeletonize(labels, dust_threshold=0)
  
  # single voxels don't get skeletonized
  assert len(skels) == 1

def test_solid_image():
  labels = np.ones( (128, 128, 128), dtype=bool)  
  skels = kimimaro.skeletonize(labels, fix_borders=True)

  assert len(skels) == 1

def test_binary_image():
  labels = np.ones( (256, 256, 3), dtype=bool)
  labels[-1,0] = 0
  labels[0,-1] = 0
  
  skels = kimimaro.skeletonize(labels, fix_borders=False)

  assert len(skels) == 1

@pytest.mark.parametrize('fill_holes', (True, False))
def test_square(fill_holes):
  labels = np.ones( (1000, 1000), dtype=np.uint8)
  labels[-1,0] = 0
  labels[0,-1] = 0
  
  teasar_params = {
    "scale": 1.5, 
    "const": 300,
    "pdrf_scale": 100000,
    "pdrf_exponent": 4,
    "soma_acceptance_threshold": 3500,
    "soma_detection_threshold": 750,
    "soma_invalidation_const": 300,
    "soma_invalidation_scale": 2
  }

  skels = kimimaro.skeletonize(labels, teasar_params=teasar_params, fix_borders=False, fill_holes=fill_holes)

  assert len(skels) == 1

  skel = skels[1]
  assert skel.vertices.shape[0] == 1000
  assert skel.edges.shape[0] == 999
  assert abs(skel.cable_length() - 999 * np.sqrt(2)) < 0.001
  assert skel.space == 'physical'

  labels = np.ones( (1000, 1000), dtype=np.uint8)
  labels[0,0] = 0
  labels[-1,-1] = 0

  skels = kimimaro.skeletonize(labels, teasar_params=teasar_params, fix_borders=False, fill_holes=fill_holes)

  assert len(skels) == 1

  skel = skels[1]
  assert skel.vertices.shape[0] == 1000
  assert skel.edges.shape[0] == 999
  assert abs(skel.cable_length() - 999 * np.sqrt(2)) < 0.001
  assert skel.space == 'physical'

def test_cube():
  labels = np.ones( (128, 128, 128), dtype=np.uint8)
  labels[0, 0, 0] = 0
  labels[-1, -1, -1] = 0
  
  skels = kimimaro.skeletonize(labels, fix_borders=False)

  assert len(skels) == 1

  skel = skels[1]
  assert skel.vertices.shape[0] == 128
  assert skel.edges.shape[0] == 127
  assert abs(skel.cable_length() - 127 * np.sqrt(3)) < 0.001
  assert skel.space == 'physical'

def test_find_border_targets():
  labels = np.zeros( (257, 257), dtype=np.uint8)
  labels[1:-1,1:-1] = 1 

  dt = edt.edt(labels)
  targets = kimimaro.skeletontricks.find_border_targets(
    dt, labels.astype(np.uint32), wx=100, wy=100
  )

  assert len(targets) == 1
  assert targets[1] == (128, 128)

def test_fix_borders_z():
  labels = np.zeros((256, 256, 256), dtype=np.uint8)
  labels[ 64:196, 64:196, : ] = 128

  skels = kimimaro.skeletonize(
    labels,
    teasar_params={
      'const': 250,
      'scale': 10,
      'pdrf_exponent': 4,
      'pdrf_scale': 100000,
    }, 
    anisotropy=(40,32,20),
    object_ids=None, 
    dust_threshold=1000, 
    progress=True, 
    fix_branching=True, 
    in_place=False, 
    fix_borders=True
  )

  skel = skels[128]

  assert skel.space == 'physical'
  skel = skel.voxel_space()

  assert np.all(skel.vertices[:,0] == 129)
  assert np.all(skel.vertices[:,1] == 129)
  assert np.all(skel.vertices[:,2] == np.arange(256))
  assert skel.space == 'voxel'

def test_fix_borders_x():
  labels = np.zeros((256, 256, 256), dtype=np.uint8)
  labels[ :, 64:196, 64:196 ] = 128

  skels = kimimaro.skeletonize(
    labels,
    teasar_params={
      'const': 250,
      'scale': 10,
      'pdrf_exponent': 4,
      'pdrf_scale': 100000,
    }, 
    anisotropy=(1,1,1),
    object_ids=None, 
    dust_threshold=1000, 
    progress=True, 
    fix_branching=True, 
    in_place=False, 
    fix_borders=True
  )

  skel = skels[128]

  assert np.all(skel.vertices[:,0] == np.arange(256))
  assert np.all(skel.vertices[:,1] == 129)
  assert np.all(skel.vertices[:,2] == 129)

def test_fix_borders_y():
  labels = np.zeros((256, 256, 256), dtype=np.uint8)
  labels[ 64:196, :, 64:196 ] = 128

  skels = kimimaro.skeletonize(
    labels,
    teasar_params={
      'const': 250,
      'scale': 10,
      'pdrf_exponent': 4,
      'pdrf_scale': 100000,
    }, 
    anisotropy=(1,1,1),
    object_ids=None, 
    dust_threshold=1000, 
    progress=True, 
    fix_branching=True, 
    in_place=False, 
    fix_borders=True
  )

  skel = skels[128]

  assert np.all(skel.vertices[:,0] == 129)
  assert np.all(skel.vertices[:,1] == np.arange(256))
  assert np.all(skel.vertices[:,2] == 129)

def test_extra_targets():
  labels = np.zeros((256, 256, 1), dtype=np.uint8)
  labels[ 64:196, 64:196, : ] = 128

  def skeletonize(labels, **kwargs):
    return kimimaro.skeletonize(
      labels,
      teasar_params={
        'const': 250,
        'scale': 10,
        'pdrf_exponent': 4,
        'pdrf_scale': 100000,
      }, 
      anisotropy=(1,1,1),
      object_ids=None, 
      dust_threshold=1000, 
      progress=True, 
      fix_branching=True, 
      in_place=False, 
      fix_borders=True,
      **kwargs
    )[128]

  skel1 = skeletonize(labels)
  skel2 = skeletonize(labels, extra_targets_after=[ (65, 65, 0) ])

  assert skel1.vertices.size < skel2.vertices.size

  skel3 = skeletonize(labels, extra_targets_before=[ (65, 65, 0) ])

  assert skel3.vertices.size < skel2.vertices.size


def test_parallel():
  labels = np.zeros((256, 256, 128), dtype=np.uint8)
  labels[ 0:128, 0:128, : ] = 1
  labels[ 0:128, 128:256, : ] = 2
  labels[ 128:256, 0:128, : ] = 3
  labels[ 128:256, 128:256, : ] = 4

  skels = kimimaro.skeletonize(
    labels,
    teasar_params={
      'const': 250,
      'scale': 10,
      'pdrf_exponent': 4,
      'pdrf_scale': 100000,
    }, 
    anisotropy=(1,1,1),
    object_ids=None, 
    dust_threshold=1000, 
    progress=True, 
    fix_branching=True, 
    in_place=False, 
    fix_borders=True,
    parallel=2,
  )

  assert len(skels) == 4

def test_dimensions():
  labels = np.zeros((10,), dtype=np.uint8)
  skel = kimimaro.skeletonize(labels)

  labels = np.zeros((10,10), dtype=np.uint8)
  skel = kimimaro.skeletonize(labels)

  labels = np.zeros((10,10,10), dtype=np.uint8)
  skel = kimimaro.skeletonize(labels)

  labels = np.zeros((10,10,10,1), dtype=np.uint8)
  skel = kimimaro.skeletonize(labels)

  try:
    labels = np.zeros((10,10,10,2), dtype=np.uint8)
    skel = kimimaro.skeletonize(labels)
    assert False
  except kimimaro.DimensionError:
    pass

@pytest.mark.parametrize('axis', ('x','y'))
def test_joinability(axis):
  def skeletionize(labels, fix_borders):
    return kimimaro.skeletonize(
      labels,
      teasar_params={
        'const': 10,
        'scale': 10,
        'pdrf_exponent': 4,
        'pdrf_scale': 100000,
      }, 
      anisotropy=(1,1,1),
      object_ids=None, 
      dust_threshold=0, 
      progress=True, 
      fix_branching=True, 
      in_place=False, 
      fix_borders=fix_borders,
      parallel=1,
    )

  labels = np.zeros((256, 256, 20), dtype=np.uint8)

  if axis == 'x':
    lslice = np.s_[ 32:160, :, : ]
  elif axis == 'y':
    lslice = np.s_[ :, 32:160, : ]

  labels = np.zeros((256, 256, 20), dtype=np.uint8)
  labels[lslice] = 1

  skels1 = skeletionize(labels[:,:,:10], True)
  skels1 = skels1[1]

  skels2 = skeletionize(labels[:,:,9:], True)
  skels2 = skels2[1]
  skels2.vertices[:,2] += 9

  skels_fb = skels1.merge(skels2)
  assert len(skels_fb.components()) == 1

  skels1 = skeletionize(labels[:,:,:10], False)
  skels1 = skels1[1]

  skels2 = skeletionize(labels[:,:,9:], False)
  skels2 = skels2[1]
  skels2.vertices[:,2] += 9

  skels = skels1.merge(skels2)
  # Ususally this results in 2 connected components,
  # but random variation in how fp is handled can 
  # result in a merge near the tails.
  assert not Skeleton.equivalent(skels, skels_fb)

def test_find_cycle():
  edges = np.array([
    [0, 1],
    [1, 2],
    [2, 0],
    [2, 3],
    [2, 4]
  ], dtype=np.int32)

  cycle = kimimaro.skeletontricks.find_cycle(edges)

  assert np.all(cycle == np.array([0, 2, 1, 0]))

  edges = np.array([
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4], [4, 10], [10, 11], [11, 12], [12, 2],
    [4, 5],
    [5, 6],
    [6, 7],
  ], dtype=np.int32)

  cycle = kimimaro.skeletontricks.find_cycle(edges)
  
  assert np.all(cycle == np.array([
    2, 12, 11, 10, 4, 3, 2
  ]))

  # two loops
  edges = np.array([
    [0, 1], [0, 20], [20, 21], [21, 22], [22, 23], [23, 21],
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7], [7, 10], [10, 11], [11, 6]
  ], dtype=np.int32)

  cycle = kimimaro.skeletontricks.find_cycle(edges)
  
  assert np.all(cycle == np.array([
    21, 23, 22, 21
  ])) or np.all(cycle == np.array([ 
    6, 11, 10, 7, 6 
  ]))


def test_join_close_components_simple():
  skel = Skeleton([ 
      (0,0,0), (1,0,0), (10,0,0), (11, 0, 0)
    ], 
    edges=[ (0,1), (2,3) ],
    radii=[ 0, 1, 2, 3 ],
    vertex_types=[ 0, 1, 2, 3 ],
    segid=1337,
  )

  assert len(skel.components()) == 2

  res = kimimaro.join_close_components(skel, radius=np.inf)
  assert len(res.components()) == 1

  res = kimimaro.join_close_components(skel, radius=9)
  assert len(res.components()) == 1
  assert np.all(res.edges == [[0,1], [1,2], [2,3]])

  res = kimimaro.join_close_components(skel, radius=8.5)
  assert len(res.components()) == 2

def test_join_close_components_complex():
  skel = Skeleton([ 
      (0,0,0), (1,0,0),    (4,0,0), (6,0,0),        (20,0,0), (21, 0, 0),
      

      (0,0,5), 
      (0,0,10),
    ], 
    edges=[ (0,1), (2,3), (4,5), (6,7) ],
  )

  assert len(skel.components()) == 4

  res = kimimaro.join_close_components(skel, radius=np.inf)
  assert len(res.components()) == 1

  assert np.all(res.edges == [[0,1], [0,3], [1,2], [3,4], [4,5], [5,6], [6,7]])

def test_join_close_components_by_radius():
  skel = Skeleton([ 
      (0,0,0), (1,0,0), (5,0,0), (11, 0, 0)
    ], 
    edges=[ (0,1), (2,3) ],
    radii=[ 100, 100, 100, 100 ],
    vertex_types=[ 0, 1, 2, 3 ],
    segid=1337,
  )

  res = kimimaro.join_close_components(skel, restrict_by_radius=False)
  assert len(res.components()) == 1
  assert np.all(res.edges == [[0,1], [1,2], [2,3]])

  res = kimimaro.join_close_components(skel, restrict_by_radius=True)
  assert len(res.components()) == 1
  assert np.all(res.edges == [[0,1], [1,2], [2,3]])

  skel.radii = np.array([1,1,1,1], dtype=np.float32)
  res = kimimaro.join_close_components(skel, restrict_by_radius=True)
  assert len(res.components()) == 2
  assert np.all(res.edges == [[0,1], [2,3]])

  skel.radii = np.array([1,0.9,3,1], dtype=np.float32)
  res = kimimaro.join_close_components(skel, restrict_by_radius=True)
  assert len(res.components()) == 2
  assert np.all(res.edges == [[0,1], [2,3]])

  skel.radii = np.array([1,1,3,1], dtype=np.float32)
  res = kimimaro.join_close_components(skel, restrict_by_radius=True)
  assert len(res.components()) == 1
  assert np.all(res.edges == [[0,1], [1,2], [2,3]])


def test_fill_all_holes():
  labels = np.zeros((64, 32, 32), dtype=np.uint32)

  labels[0:32,:,:] = 1
  labels[32:64,:,:] = 8

  noise = np.random.randint(low=1, high=8, size=(30, 30, 30))
  labels[1:31,1:31,1:31] = noise

  noise = np.random.randint(low=8, high=11, size=(30, 30, 30))
  labels[33:63,1:31,1:31] = noise

  noise_labels = np.unique(labels)
  assert set(noise_labels) == set([1,2,3,4,5,6,7,8,9,10])

  result = kimimaro.intake.fill_all_holes(labels)

  filled_labels = np.unique(result)
  assert set(filled_labels) == set([1,8])

def test_fix_avocados():
  labels = np.zeros((256, 256, 256), dtype=np.uint32)

  # fake clipped avocado
  labels[:50, :40, :30] = 1 
  labels[:25, :20, :25] = 2

  # double avocado
  labels[50:100, 40:100, 30:80] = 3
  labels[60:90, 50:90, 40:70] = 4
  labels[60:70, 51:89, 41:69] = 5

  # not an avocado
  labels[200:,200:,200:] = 6 # not a pit
  labels[150:200,200:,200:] = 7 # not a fruit

  fn = lambda lbls: edt.edt(lbls)
  dt = fn(labels)

  labels, dbf, remapping = kimimaro.intake.engage_avocado_protection(
    labels, dt, { 1:1, 2:2, 3:3, 4:4, 5:5, 6:6, 7:7 },
    soma_detection_threshold=1, 
    edtfn=fn, 
    progress=True
  )

  uniq = set(np.unique(labels))
  assert uniq == set([0, 1, 2, 3, 4]) # 0,2,5 renumbered
  assert np.all(labels[:50, :40, :30] == 1)
  assert np.all(labels[50:100, 40:100, 30:80] == 2)
  assert np.all(labels[150:200,200:,200:] == 3)
  assert np.all(labels[200:,200:,200:] == 4)


def test_cross_sectional_area():
  labels = np.ones((100,3,3), dtype=bool, order="F")

  vertices = np.array([
    [x,1,1] for x in range(labels.shape[0])
  ])

  edges = np.array([
    [x,x+1] for x in range(labels.shape[0] - 1)
  ])

  skel = Skeleton(vertices, edges, segid=1)
  skel = kimimaro.cross_sectional_area(labels, skel, smoothing_window=5)

  assert len(skel.cross_sectional_area == 100)
  assert np.all(skel.cross_sectional_area == 9)


def test_moving_average():

  data = np.array([])
  assert np.all(moving_average(data, 1) == data)
  assert np.all(moving_average(data, 2) == data)

  data = np.array([1,1,1,1,1,1,1,1,1,1,1])
  assert np.all(moving_average(data, 1) == data)

  data = np.array([1,1,1,1,1,1,1,1,1,1,1,1])
  assert np.all(moving_average(data, 1) == data)

  data = np.array([1,1,1,1,1,10,1,1,1,1,1])
  assert np.all(moving_average(data, 1) == data)

  data = np.array([1,1,1,1,1,1,1,1,1,1,1])
  assert np.all(moving_average(data, 2) == data)

  data = np.array([0,1,1,1,1,1,1,1,1,1,0])
  ans = np.array([
    0,0.5,1,1,1,1,1,1,1,1,0.5
  ])
  assert np.all(moving_average(data, 2) == ans)

  data = np.array([0,1,1,1,1,1,1,1,1,1,0])
  ans = np.array([
    1/3,1/3,2/3,1,1,1,1,1,1,1,2/3
  ])
  res = moving_average(data, 3)
  assert np.all(res == ans)
  assert len(ans) == len(data)

def test_no_fix_branching(connectomics_data):
  kimimaro.skeletonize(connectomics_data[:,:,100], fix_branching=False)


def test_remove_row():
  arr = np.array([
    [0,1],
    [1,2],
    [2,1],
    [2,2],
    [2,3],
    [3,4],
  ])

  result = kimimaro.post.remove_row(arr, np.array([[1,2]]))

  assert np.all(result == np.array([[0,1],[2,2],[2,3],[3,4]]))

  arr = np.array([
    []
  ])

  result = kimimaro.post.remove_row(arr, np.array([[1,2]]))

  assert np.all(result == np.array([]))

def test_cross_sectional_area():
  labels = np.ones([100,100,100], dtype=np.uint8)
  skel = kimimaro.skeletonize(labels, teasar_params={
    "pdrf_exponent": 16,

  })[1]

  xsa_1 = cross_sectional_area(labels, skel, step=1).cross_sectional_area
  xsa_10 = cross_sectional_area(labels, skel, step=10).cross_sectional_area

  assert np.all(xsa_1[xsa_10 == 0] != xsa_10[xsa_10 == 0])
  assert np.all(xsa_1[xsa_10 > 0] == xsa_10[xsa_10 > 0])
  assert np.any(xsa_1 == 10000)

  terminals = skel.terminals()
  assert np.all(xsa_10[terminals] > 0)
  assert np.all(xsa_10[terminals] > 0)

  try:
    cross_sectional_area(labels, skel, step=-1)
  except AssertionError:
    pass
  
def test_postprocess():
  skel = Skeleton([ 
      (0,0,0), (1,0,0),    (4,0,0), (6,0,0),        (20,0,0), (21, 0, 0),
      

      (0,0,5), 
      (0,0,10),
    ], 
    edges=[ (0,1), (2,3), (4,5), (6,7), (0,7), (1,6) ],
  )

  res_skel = kimimaro.post.postprocess(skel, dust_threshold=0, tick_threshold=0)

  ans = Skeleton([ 
      (4,0,0), (6,0,0),        (20,0,0), (21, 0, 0),
    ], 
    edges=[ (0,1), (2,3) ],
  )

  assert Skeleton.equivalent(res_skel, ans)

def _zeroed_set(arr):
    return set(map(tuple, np.argwhere(arr == 0).tolist()))

def _expected_corner_cube(coord, radius, shape, anisotropy=(1.0, 1.0, 1.0)):
    # lo = max(0, int(coord[i] - radius / w[i]))
    # hi = min(shape[i] - 1, int(0.5 + coord[i] + radius / w[i]))
    bbox = []
    for i in range(3):
        lo = max(0, int(coord[i] - radius / anisotropy[i]))
        hi = min(shape[i] - 1, int(0.5 + coord[i] + radius / anisotropy[i]))
        bbox.append((lo, hi))
    return {
        (a, b, c)
        for a in range(bbox[0][0], bbox[0][1] + 1)
        for b in range(bbox[1][0], bbox[1][1] + 1)
        for c in range(bbox[2][0], bbox[2][1] + 1)
    }

def test_roll_invalidation_cube_cubic_isotropic():
    # Confirm cubic+isotropic case.
    labels = np.ones((10, 10, 10), dtype=np.uint8)
    dbf = np.zeros((10, 10, 10), dtype=np.float32)
    path = [(5, 5, 5)]

    count, labels_out = kimimaro.skeletontricks.roll_invalidation_cube(
        labels, dbf, path, 0.0, 2.0, anisotropy=(1.0, 1.0, 1.0),
    )

    expected = _expected_corner_cube((5, 5, 5), 2.0, (10, 10, 10), (1.0, 1.0, 1.0))
    assert count == len(expected) == 125
    assert _zeroed_set(labels_out) == expected

def test_roll_invalidation_cube_asymmetric_volume():
    labels = np.ones((3, 4, 5), dtype=np.uint8)
    dbf = np.zeros((3, 4, 5), dtype=np.float32)
    path = [(2, 3, 4)]

    count, labels_out = kimimaro.skeletontricks.roll_invalidation_cube(
        labels, dbf, path, 0.0, 1.0, anisotropy=(1.0, 1.0, 1.0),
    )

    expected = {
        (1, 2, 3), (1, 2, 4), (1, 3, 3), (1, 3, 4),
        (2, 2, 3), (2, 2, 4), (2, 3, 3), (2, 3, 4),
    }
    assert count == 8
    assert _zeroed_set(labels_out) == expected

def test_roll_invalidation_cube_anisotropic_axis_ordering():
    labels = np.ones((10, 10, 10), dtype=np.uint8)
    dbf = np.zeros((10, 10, 10), dtype=np.float32)
    path = [(5, 5, 5)]
    anisotropy = (1.0, 2.0, 4.0)

    count, labels_out = kimimaro.skeletontricks.roll_invalidation_cube(
        labels, dbf, path, 0.0, 3.0, anisotropy=anisotropy,
    )

    zeroed = _zeroed_set(labels_out)
    axis_widths = [
        max(c[i] for c in zeroed) - min(c[i] for c in zeroed) + 1
        for i in range(3)
    ]
    # Lowest weight -> widest spread; highest weight -> narrowest.
    assert axis_widths[0] >= axis_widths[1] >= axis_widths[2]

def test_roll_invalidation_cube_degenerate_x_bbox():
    labels = np.ones((13, 17, 14), dtype=np.uint8)
    dbf = np.zeros((13, 17, 14), dtype=np.float32)
    # r/wx_post_layout_patch = 0.965 / 2.58 = 0.374, so minx == maxx == 0.
    # bbox is 1 (x) * 3 (y, [14..16]) * 3 (z, [0..2]) = 9 cells.
    path = [(1, 16, 0)]

    count, _ = kimimaro.skeletontricks.roll_invalidation_cube(
        labels, dbf, path, 0.0, 0.965, anisotropy=(0.94, 0.93, 2.58),
    )
    assert count == 9

def test_roll_invalidation_cube_random_fixtures():
    rng = np.random.default_rng(seed=0xDECAFBAD)
    mismatches = []

    for trial in range(100):
        shape = tuple(int(s) for s in rng.integers(8, 24, size=3))
        labels = np.ones(shape, dtype=np.uint8)
        dbf = np.zeros(shape, dtype=np.float32)
        n_path = int(rng.integers(1, 4))
        path = [
            tuple(int(rng.integers(0, s)) for s in shape)
            for _ in range(n_path)
        ]
        radius = float(rng.uniform(0.5, 3.0))
        anisotropy = tuple(float(rng.uniform(0.5, 4.0)) for _ in range(3))

        count, labels_out = kimimaro.skeletontricks.roll_invalidation_cube(
            labels.copy(), dbf, path, 0.0, radius, anisotropy=anisotropy,
        )

        expected = set()
        for coord in path:
            expected |= _expected_corner_cube(coord, radius, shape, anisotropy)

        actual = _zeroed_set(labels_out)
        if actual != expected or count != len(expected):
            mismatches.append({
                "trial": trial, "shape": shape, "path": path,
                "radius": radius, "aniso": anisotropy,
                "count_returned": count, "count_expected": len(expected),
                "missing_voxels": sorted(expected - actual)[:5],
                "extra_voxels": sorted(actual - expected)[:5],
            })

    assert not mismatches, (
        f"{len(mismatches)}/100 random fixtures disagree with geometric "
        f"reference. First: {mismatches[0]}"
    )

def _make_inputs(shape, seed, order):
    rng = np.random.default_rng(seed)
    L = np.ones(shape, dtype=np.uint8)
    D = rng.uniform(0.8, 2.5, size=shape).astype(np.float32)
    if order == 'C':
        return np.ascontiguousarray(L), np.ascontiguousarray(D)
    return np.asfortranarray(L), np.asfortranarray(D)

EQUIV_CASES = [
    ((8, 8, 8),    [(4, 4, 4)],            (1.0, 1.0, 1.0), 1.0, 0.0, 0),
    ((8, 8, 8),    [(4, 4, 4)],            (1.0, 2.0, 4.0), 1.0, 0.0, 0),
    ((10, 12, 14), [(3, 4, 5), (6, 7, 8)], (1.0, 1.0, 1.0), 1.0, 1.0, 1),
    ((10, 12, 14), [(3, 4, 5), (6, 7, 8)], (2.0, 1.0, 0.5), 1.5, 0.5, 1),
    ((16, 8, 4),   [(8, 4, 2)],            (1.0, 1.0, 1.0), 1.0, 0.5, 3),
    ((4, 8, 16),   [(2, 4, 8)],            (1.0, 1.0, 1.0), 1.0, 0.5, 4),
    ((10, 10, 10), [(0, 0, 0), (9, 9, 9)], (1.0, 1.0, 1.0), 1.0, 1.0, 5),
]

@pytest.mark.parametrize("shape,path,aniso,scale,const,seed", EQUIV_CASES)
def test_c_and_f_produce_same_logical_result(shape, path, aniso, scale, const, seed):
    L_c, D_c = _make_inputs(shape, seed, 'C')
    L_f, D_f = _make_inputs(shape, seed, 'F')
    assert np.array_equal(L_c, L_f)
    assert np.array_equal(D_c, D_f)

    inv_c, out_c = kimimaro.skeletontricks.roll_invalidation_cube(L_c, D_c, path, scale, const, aniso)
    inv_f, out_f = kimimaro.skeletontricks.roll_invalidation_cube(L_f, D_f, path, scale, const, aniso)

    assert inv_c == inv_f, "invalidated count differs between C and F"
    assert np.array_equal(out_c, out_f), "voxel set differs between C and F"

@pytest.mark.parametrize("order", ['C', 'F'])
def test_output_preserves_input_layout(order):
    L, D = _make_inputs((10, 12, 14), seed=0, order=order)
    _, out = kimimaro.skeletontricks.roll_invalidation_cube(L, D, [(5, 6, 7)], 1.0, 0.5)
    if order == 'C':
        assert out.flags.c_contiguous and not out.flags.f_contiguous
    else:
        assert out.flags.f_contiguous and not out.flags.c_contiguous

def test_singleton_shape_runs_without_crashing():
    L = np.ones((1, 1, 1), dtype=np.uint8)
    D = np.ones((1, 1, 1), dtype=np.float32)
    assert L.flags.c_contiguous and L.flags.f_contiguous
    inv, out = kimimaro.skeletontricks.roll_invalidation_cube(L, D, [(0, 0, 0)], 1.0, 1.0)
    assert int(inv) >= 0
    assert out is L

@pytest.mark.parametrize("labels_order,dbf_order", [
    ('C', 'C'), ('C', 'F'), ('F', 'C'), ('F', 'F'),
])
def test_dbf_layout_mismatch_is_normalized(labels_order, dbf_order):
    shape = (10, 12, 14)
    rng = np.random.default_rng(0)
    raw_dbf = rng.uniform(0.8, 2.5, size=shape).astype(np.float32)
    path = [(3, 4, 5), (6, 7, 8)]

    L = np.ones(shape, dtype=np.uint8, order=labels_order)
    D = (np.asfortranarray(raw_dbf) if dbf_order == 'F'
         else np.ascontiguousarray(raw_dbf))

    # Caller's DBF must not be mutated.
    d_id, d_flags, d_data = id(D), (D.flags.c_contiguous, D.flags.f_contiguous), D.copy()

    inv, out = kimimaro.skeletontricks.roll_invalidation_cube(L, D, path, 1.0, 0.5)

    assert id(D) == d_id
    assert (D.flags.c_contiguous, D.flags.f_contiguous) == d_flags
    assert np.array_equal(D, d_data), "caller's DBF was mutated"

    # And the result must match the all-aligned baseline.
    L_ref = np.ones(shape, dtype=np.uint8, order=labels_order)
    D_ref = (np.asfortranarray(raw_dbf) if labels_order == 'F'
             else np.ascontiguousarray(raw_dbf))
    inv_ref, out_ref = kimimaro.skeletontricks.roll_invalidation_cube(L_ref, D_ref, path, 1.0, 0.5)
    assert inv == inv_ref
    assert np.array_equal(out, out_ref)


def create_sphere(radius, shape):
  y, x, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
  dist = np.sqrt((y - shape[0]/2)**2 + (x - shape[1]/2)**2 + (z - shape[2]/2)**2)
  sphere = dist <= radius
  return sphere.astype(np.uint8)

def test_soma_root():
  sphere = create_sphere(100, [200,200,200])

  teasar_params = {
    "scale": 1.5, 
    "const": 300,
    "pdrf_scale": 100000,
    "pdrf_exponent": 4,
    "soma_acceptance_threshold": 20,
    "soma_detection_threshold": 30,
    "soma_invalidation_const": 300,
    "soma_invalidation_scale": 2
  }

  skels = kimimaro.skeletonize(
    sphere, 
    teasar_params=teasar_params,
  )
  skel = skels[1]

  assert skel.vertices.shape[0] == 1

  teasar_params = {
    "scale": 1.5, 
    "const": 300,
    "pdrf_scale": 100000,
    "pdrf_exponent": 4,
    "soma_acceptance_threshold": 20,
    "soma_detection_threshold": 30,
    "soma_invalidation_const": 10,
    "soma_invalidation_scale": 0.5
  }

  skels = kimimaro.skeletonize(
    sphere, 
    teasar_params=teasar_params,
  )
  skel = skels[1]

  assert skel.vertices.shape[0] > 1

def test_cross_sectional_area_runs():
  import crackle
  arr = np.ones([200,200,200], dtype=np.uint8, order="F")
  
  vertices = np.array([[100,100,100], [101,100,100]], dtype=np.float32)
  edges = np.array([[0,1]], dtype=np.uint32)

  skel = Skeleton(vertices, edges, segid=1)
  skel = kimimaro.cross_sectional_area(arr, skel)
  assert np.all(skel.cross_sectional_area == np.array([40000, 40000]))

  arr = crackle.compressa(arr)
  skel = kimimaro.cross_sectional_area(arr, skel)
  assert np.all(skel.cross_sectional_area == np.array([40000, 40000]))