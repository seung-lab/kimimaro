from typing import Dict, Union, List, Tuple, Optional

from collections import defaultdict
import copy
import os

import numpy as np
import numpy.typing as npt
import scipy.ndimage
from tqdm import tqdm

from osteoid import Skeleton, Bbox, Vec

import kimimaro.skeletontricks

import cc3d
from crackle import CrackleArray
import dijkstra3d
import fastremap
import fill_voids
import xs3d

XS_PROP = {
  "id": "cross_sectional_area",
  "data_type": "float32",
  "num_components": 1,
}

XS_CONTACT_PROP = {
  "id": "cross_sectional_area_contacts",
  "data_type": "uint8",
  "num_components": 1,  
}

def toabs(path):
  path = os.path.expanduser(path)
  return os.path.abspath(path)

def mkdir(path):
  path = toabs(path)

  try:
    if path != '' and not os.path.exists(path):
      os.makedirs(path)
  except OSError as e:
    if e.errno == 17: # File Exists
      time.sleep(0.1)
      return mkdir(path)
    else:
      raise

  return path

def extract_skeleton_from_binary_image(image):
  verts, edges = kimimaro.skeletontricks.extract_edges_from_binary_image(image)
  return Skeleton(verts, edges)

def compute_cc_labels(all_labels, voxel_graph = None):
  if isinstance(all_labels, CrackleArray):
    if voxel_graph is not None:
      all_labels = all_labels[:]
    else:
      return all_labels.connected_components(
        connectivity=26,
        memory_target=int(500e6), 
        return_mapping=True,
      )

  tmp_labels = all_labels
  if np.dtype(all_labels.dtype).itemsize > 1:
    tmp_labels, remapping = fastremap.renumber(all_labels, in_place=False)

  if voxel_graph is not None:
    cc_labels = cc3d.color_connectivity_graph(voxel_graph, connectivity=26)
    cc_labels *= all_labels > 0
  else:
    cc_labels = cc3d.connected_components(tmp_labels)
  
  cc_labels = fastremap.refit(cc_labels)

  del tmp_labels
  remapping = kimimaro.skeletontricks.get_mapping(all_labels, cc_labels) 
  return cc_labels, remapping

def find_objects(labels):
  """  
  scipy.ndimage.find_objects performs about 7-8x faster on C 
  ordered arrays, so we just do it that way and convert
  the results if it's in F order.
  """
  if isinstance(labels, CrackleArray):
    bbxes = labels.bounding_boxes()
    bbxes.pop(0)
    result = list(bbxes.items())
    result.sort(key=lambda x: x[0])
    return [ x[1] for x in result ]

  if labels.flags['C_CONTIGUOUS']:
    return scipy.ndimage.find_objects(labels)
  else:
    all_slices = scipy.ndimage.find_objects(labels.T)
    return [ (slcs and slcs[::-1]) for slcs in all_slices ]    

def add_property(skel, prop):
  needs_prop = True
  for skel_prop in skel.extra_attributes:
    if skel_prop["id"] == prop["id"]:
      needs_prop = False
      break

  if needs_prop:
    skel.extra_attributes.append(prop)

def shape_iterator(all_labels, skeletons, fill_holes, in_place, progress, fn):
  iterator = skeletons
  if type(skeletons) == dict:
    iterator = skeletons.values()
    total = len(skeletons)
  elif hasattr(skeletons, "vertices"):
    iterator = [ skeletons ]
    total = 1
  else:
    total = len(skeletons)

  if all_labels.dtype == bool:
    remapping = { True: 1, False: 0, 1:1, 0:0 }
  else:
    all_labels, remapping = fastremap.renumber(all_labels, in_place=in_place)

  all_slices = find_objects(all_labels)

  with tqdm(iterator, desc="Labels", disable=(not progress), total=total) as pbar:
    for skel in pbar:
      if all_labels.dtype == bool:
        label = 1
      else:
        label = skel.id

      pbar.set_postfix(label=str(label))

      if label == 0:
        continue

      if label not in remapping:
        continue

      label = remapping[label]
      slices = all_slices[label - 1]
      if slices is None:
        continue

      roi = Bbox.from_slices(slices)
      if roi.volume() <= 1:
        continue

      roi.grow(1)
      roi.minpt = Vec.clamp(roi.minpt, Vec(0,0,0), roi.maxpt)
      slices = roi.to_slices()

      binimg = np.asfortranarray(all_labels[slices] == label)
      if fill_holes:
        binimg = fill_voids.fill(binimg, in_place=True)

      fn(skel, binimg, roi)

  return iterator

def cross_sectional_area_single(
  binimg:npt.NDArray[np.bool_], 
  skel:Skeleton, 
  roi:Optional[Bbox] = None,
  anisotropy:npt.NDArray[np.float32] = np.array([1,1,1], dtype=np.float32),
  smoothing_window:int = 1,
  progress:bool = False,
  in_place:bool = False,
  multipass:bool = False,
  repair_contacts:bool = False,
  visualize_section_planes:bool = False,
  step:int = 1,
) -> Skeleton:
  """
  Analyze the cross sectional area for a single skeleton given 
  an overlapping binary image. For many skeletons at once, 
  use cross_sectional_area which may be faster.

  When the smoothing_window is >1, these plane normal 
  vectors will be smoothed with a rolling average. This
  is useful since there can be high frequency
  oscillations in the skeleton.

  This function will add the following attributes to
  each skeleton provided.

  skel.cross_sectional_area: float32 array of cross 
    sectional area per a vertex.

  skel.cross_sectional_area_contacts: uint8 array
    where non-zero entries indicate that the image
    border was contacted during the cross section
    computation, indicating a possible underestimate.

    The first six bits are a bitfield xxyyzz that
    tell you which image faces were touched and
    alternate from low (0) to high (size-1).

  multipass: When True, preserve existing cross_sectional_area
    and contact values and allow values with zero to be recalculated.
    This is useful for example, when using a large skeleton with
    different sections of an image. Very similar to repair_contacts,
    except that any vertex can be considered, not just contacts.

  repair_contacts: When True, only examine vertices
    that have a nonzero value for 
    skel.cross_sectional_area_contacts. This is intended
    to be used as a second pass after widening the image.

  visualize_section_planes: For debugging, paint section planes
    and display them using microviewer.

  step: when > 1, skip (step-1) vertices. This can be used to
    go faster. These days, evaluating a single vertex takes 
    between a few hundred microseconds to a few thousand microseconds.
      example calculation: 
      1 msec x 100,000 vertices = 100 sec
      A neuron I recently examined had over 300,000 vertices across 
      the entire dataset.
      Kimimaro's benchmark task produced 622,293 vertices over 1667 objects 
      using reasonable parameters and took a little over 4 minutes on an M3 
      processor (or about 2.5 msec/vertex). The most expensive shape was the soma.
  """
  assert step > 0
  assert smoothing_window > 0

  cross_sections = None
  if visualize_section_planes:
    cross_sections = np.zeros(binimg.shape, dtype=np.uint32, order="F")

  if skel.space == "physical":
    all_verts = (skel.vertices / anisotropy).round().astype(int)
  else:
    all_verts = np.copy(skel.vertices)

  if roi is not None:
    all_verts -= roi.minpt

  mapping = { tuple(v): i for i, v in enumerate(all_verts) }

  visited = np.zeros([ all_verts.shape[0] ], dtype=bool)

  if repair_contacts or (multipass and hasattr(skel, "cross_sectional_area")):
    areas = skel.cross_sectional_area
    contacts = skel.cross_sectional_area_contacts
  else:
    areas = np.zeros([all_verts.shape[0]], dtype=np.float32)
    contacts = np.zeros([all_verts.shape[0]], dtype=np.uint8)

  branch_pts = set(skel.branches())
  branch_pt_vals = defaultdict(list)

  paths = skel.paths()

  normal = np.array([1,0,0], dtype=np.float32)

  shape = np.array(binimg.shape)

  try:
    xs3d.set_shape(binimg)
    
    for path in tqdm(paths, disable=(not progress), desc="Cross Section Analysis Paths"):
      if skel.space == "physical":
        path = (path / anisotropy).round().astype(int)
      if roi is not None:
        path -= roi.minpt

      normals = (path[1:] - path[:-1]).astype(np.float32)
      normals = np.concatenate([ normals, [normals[-1]] ])

      # Running the filter in the forward and then backwards
      # direction eliminates phase shift.
      normals = moving_average(normals, smoothing_window)
      normals = moving_average(normals[::-1], smoothing_window)[::-1]

      normals /= np.linalg.norm(normals, axis=1, keepdims=True)   

      end_i = len(path) - 1
      ct = 0

      for i, vert in enumerate(path):
        ct += 1

        if ct < step and not (i == 0 or i == end_i):
          continue
        elif ct == step:
          ct = 0

        if ( 
             (vert[0] < 0) 
          or (vert[0] >= shape[0])
          or (vert[1] < 0) 
          or (vert[1] >= shape[1])
          or (vert[2] < 0) 
          or (vert[2] >= shape[2])
        ):
          continue

        idx = mapping[tuple(vert)]
        normal = normals[i]

        if (
          areas[idx] == 0 
          or (idx in branch_pts) 
          or (repair_contacts and contacts[idx] > 0 and not visited[idx])
        ):
          visited[idx] = True
          areas[idx], contact = xs3d.cross_sectional_area(
            binimg, vert, 
            normal, anisotropy,
            return_contact=True,
            use_persistent_data=True,
          )
          if repair_contacts:
            contacts[idx] = contact
          else:
            contacts[idx] |= contact # accumulate for branch points
          if idx in branch_pts:
            branch_pt_vals[idx].append(areas[idx])
          if visualize_section_planes:
            img = xs3d.cross_section(
              binimg, vert, 
              normal, anisotropy,
            )
            cross_sections[img > 0] = idx
  finally:
    xs3d.clear_shape()

  if visualize_section_planes:
    import microviewer
    microviewer.view(cross_sections, seg=True)

  for idx, vals in branch_pt_vals.items():
    areas[idx] = sum(vals) / len(vals)

  skel.cross_sectional_area = areas
  skel.cross_sectional_area_contacts = contacts

  add_property(skel, XS_PROP)
  add_property(skel, XS_CONTACT_PROP)

  return skel


def cross_sectional_area(
  all_labels:np.ndarray, 
  skeletons:Union[dict[int,Skeleton],list[Skeleton],Skeleton],
  anisotropy:np.ndarray = np.array([1,1,1], dtype=np.float32),
  smoothing_window:int = 5,
  progress:bool = False,
  multipass:bool = False,
  repair_contacts:bool = False,
  visualize_section_planes:bool = False,
  step:int = 1,
  voxel_graph:Optional[npt.NDArray[np.uint32]] = None,
  dense_sampling:bool = False,
  dense_sampling_degrees:float = 15.0,
  dense_sampling_radius_from_branch:float = None,
) -> Union[dict[int,Skeleton],list[Skeleton],Skeleton]:
  """
  Given a set of skeletons, find the cross sectional area
  for each vertex indicated by the sectioning plane
  defined by the vector pointing to the next vertex.

  When the smoothing_window is >1, these plane normal 
  vectors will be smoothed with a rolling average. This
  is useful since there can be high frequency
  oscillations in the skeleton.

  This function will add the following attributes to
  each skeleton provided.

  skel.cross_sectional_area: float32 array of cross 
    sectional area per a vertex.

  skel.cross_sectional_area_contacts: uint8 array
    where non-zero entries indicate that the image
    border was contacted during the cross section
    computation, indicating a possible underestimate.

    The first six bits are a bitfield xxyyzz that
    tell you which image faces were touched and
    alternate from low (0) to high (size-1).

  multipass: When True, preserve existing cross_sectional_area
    and contact values and allow values with zero to be recalculated.
    This is useful for example, when using a large skeleton with
    different sections of an image. Very similar to repair_contacts,
    except that any vertex can be considered, not just contacts.

  repair_contacts: When True, only examine vertices
    that have a nonzero value for 
    skel.cross_sectional_area_contacts. This is intended
    to be used as a second pass after widening the image.

  visualize_section_planes: For debugging, paint section planes
    and display them using microviewer.

  step: when > 1, skip (step-1) vertices. This can be used to
    go faster. These days, evaluating a single vertex takes 
    between a few hundred microseconds to a few thousand microseconds.
      example calculation: 
      1 msec x 100,000 vertices = 100 sec
      A neuron I recently examined had over 300,000 vertices across 
      the entire dataset.
      Kimimaro's benchmark task produced 622,293 vertices over 1667 objects 
      using reasonable parameters and took a little over 4 minutes on an M3 
      processor (or about 2.5 msec/vertex). The most expensive shape was the soma.

  dense_sampling: if the smoothed normals are not accurate enough, you can
    force sampling by rotating the normal around a sphere and picking the 
    minimum area for each point. This is expensive!
  dense_sampling_degrees: This is the number of degrees to rotate the
    vector by. The number of tests are (180 / sampling_degrees)^2 since
    we need to sample along two axes theta and phi.
  dense_sampling_radius_from_branch: only perform dense sampling within X
    distance of a branch point (which is where the ordinary estimate is
    most likely to be off).
  """
  assert step > 0
  assert smoothing_window > 0
  assert dense_sampling_radius_from_branch is None or dense_sampling_radius_from_branch >= 0.0

  def cross_sectional_area_helper(skel, binimg, roi, segid=None):
    cross_sections = None
    if visualize_section_planes:
      cross_sections = np.zeros(binimg.shape, dtype=np.uint32, order="F")

    if voxel_graph:
      binimg = fastmorph.erode_autapses(binimg, voxel_graph)

    if skel.space == "physical":
      all_verts = (skel.vertices / anisotropy).round().astype(int)
    else:
      all_verts = np.copy(skel.vertices)

    all_verts -= roi.minpt

    mapping = { tuple(v): i for i, v in enumerate(all_verts) }

    visited = np.zeros([ all_verts.shape[0] ], dtype=bool)

    if repair_contacts or (multipass and hasattr(skel, "cross_sectional_area")):
      areas = skel.cross_sectional_area
      contacts = skel.cross_sectional_area_contacts
    else:
      areas = np.zeros([all_verts.shape[0]], dtype=np.float32)
      contacts = np.zeros([all_verts.shape[0]], dtype=np.uint8)

    branch_pts = skel.branches()
    branch_pts_set = set(branch_pts)
    branch_pt_vals = defaultdict(list)

    paths = skel.paths()

    normal = np.array([1,0,0], dtype=np.float32) * anisotropy

    shape = np.array(binimg.shape)
    dense_sampling_candidates = None

    for path in paths:
      if dense_sampling and dense_sampling_radius_from_branch is not None:
        dense_sampling_candidates = nearest_distance_to(path, skel.vertices[branch_pts]) <= dense_sampling_radius_from_branch

      if skel.space == "physical":
        path = (path / anisotropy).round().astype(int)
      path -= roi.minpt

      normals = (path[1:] - path[:-1]).astype(np.float32) * anisotropy
      normals = np.concatenate([ normals, [normals[-1]] ])

      # Running the filter in the forward and then backwards
      # direction eliminates phase shift.
      normals = moving_average(normals, smoothing_window)
      normals = moving_average(normals[::-1], smoothing_window)[::-1]

      norms = np.linalg.norm(normals, axis=1, keepdims=True)   
      norms[norms == 0] = 1
      normals /= norms

      end_i = len(path) - 1
      ct = 0

      for i, vert in enumerate(path):
        ct += 1

        if ct < step and not (i == 0 or i == end_i):
          continue
        elif ct == step:
          ct = 0

        if ( 
             (vert[0] < 0) 
          or (vert[0] >= shape[0])
          or (vert[1] < 0) 
          or (vert[1] >= shape[1])
          or (vert[2] < 0) 
          or (vert[2] >= shape[2])
        ):
          continue

        idx = mapping[tuple(vert)]
        normal = normals[i]

        if (
          areas[idx] == 0 
          or (idx in branch_pts_set) 
          or (repair_contacts and contacts[idx] > 0 and not visited[idx])
        ):
          visited[idx] = True

          if dense_sampling and (dense_sampling_candidates is None or dense_sampling_candidates[i]):
            areas[idx], contact = find_minimum_cross_section_by_spherical_sampling(
              binimg, vert, 
              normal, anisotropy,
              segid=segid,
              sampling_degrees=dense_sampling_degrees,
            )
          else:
            areas[idx], contact = xs3d.cross_sectional_area(
              binimg, vert, 
              normal, anisotropy,
              return_contact=True,
              use_persistent_data=True,
              segid=segid,
            )
          if repair_contacts:
            contacts[idx] = contact
          else:
            contacts[idx] |= contact # accumulate for branch points
          if idx in branch_pts_set:
            branch_pt_vals[idx].append(areas[idx])
          if visualize_section_planes:
            img = xs3d.cross_section(
              binimg, vert, 
              normal, anisotropy,
            )
            cross_sections[img > 0] = idx

    if visualize_section_planes:
      import microviewer
      microviewer.view(cross_sections, seg=True)

    if not dense_sampling:
      for idx, vals in branch_pt_vals.items():
        areas[idx] = sum(vals) / len(vals)

    skel.add_vertex_attribute("cross_sectional_area", areas)
    skel.cross_sectional_area = areas
    skel.add_vertex_attribute("cross_sectional_area_contacts", contacts)
    skel.cross_sectional_area_contacts = contacts

  if hasattr(skeletons, "vertices"):
    skel_labels = [ skeletons.id ]
  elif isinstance(skeletons, dict):
    skel_labels = list(skeletons.keys())
  else:
    skel_labels = [ skel.id for skel in skeletons ]

  if hasattr(skeletons, "vertices"):
    skel_dict = { skeletons.id: skeletons }
  elif isinstance(skeletons, dict):
    skel_dict = skeletons
  else:
    skel_dict = { skel.id: skel for skel in iter(skeletons) }

  try:
    xs3d.set_shape(all_labels)

    if isinstance(all_labels, CrackleArray):
      bboxes = all_labels.bounding_boxes()
      iterator = tqdm(
        all_labels.each(crop=True, labels=skel_labels),
        disable=(not progress),
        desc="Cross Section Analysis Paths"
      )
      for label, binimg in iterator:
        if label == 0:
          continue
        slc = Bbox.from_slices(bboxes[label])
        cross_sectional_area_helper(skel_dict[label], binimg, slc)
    else:
      if len(skel_labels) == 1:
        uniq = set([])
        if fastremap.contains(all_labels, skel_labels[0]):
          uniq = set([skel_labels[0]])          
      else:
        uniq = set(fastremap.unique(all_labels))
        uniq.intersection_update(set(skel_labels))
        uniq.discard(0)
      iterator = tqdm(
        uniq,
        disable=(not progress),
        desc="Cross Section Analysis Paths"
      )
      roi = Bbox([0,0,0], all_labels.shape[:3])
      for label in iterator:
        cross_sectional_area_helper(skel_dict[label], all_labels, roi, label)
  finally:
    xs3d.clear_shape()

  if hasattr(skeletons, "vertices"):
    skelitr = [ skeletons ]
  elif isinstance(skeletons, dict):
    skelitr = list(skeletons.values())
  else:
    skelitr = list(iter(skeletons))

  for skel in skelitr:
    if not skel.has("cross_sectional_area"):
      xs_area = np.full(len(skel.vertices), -1, dtype=np.float32, order="F")
      skel.add_vertex_attribute("cross_sectional_area", xs_area)
    if not skel.has("cross_sectional_area_contacts"):
      xs_area = np.full(len(skel.vertices), 0xff, dtype=np.uint8, order="F")
      skel.add_vertex_attribute("cross_sectional_area_contacts", xs_area)

  return skeletons

def oversegment(
  all_labels:np.ndarray, 
  skeletons:Union[Dict[int,Skeleton],List[Skeleton],Skeleton],
  anisotropy:np.ndarray = np.array([1,1,1], dtype=np.float32),
  progress:bool = False,
  fill_holes:bool = False,
  in_place:bool = False,
  downsample:int = 0,
) -> Tuple[np.ndarray, Union[Dict[int,Skeleton],List[Skeleton],Skeleton]]:
  """
  Use skeletons to create an oversegmentation of a pre-existing set
  of labels. This is useful for proofreading systems that work by merging
  labels.

  For each skeleton, get the feature map from its euclidean distance
  field. The final image is the composite of all these feature maps
  numbered from 1.

  Each skeleton will have a new property skel.segments that associates
  a label to each vertex.
  """
  prop = {
    "id": "segments",
    "data_type": "uint64",
    "num_components": 1,
  }

  skeletons = copy.deepcopy(skeletons)

  # Initialize segments attribute for all skeletons
  if hasattr(skeletons, "vertices"):
    skeleton_list = [skeletons]
  elif isinstance(skeletons, dict):
    skeleton_list = list(skeletons.values())
  else:
    skeleton_list = skeletons
    
  all_features = np.zeros(all_labels.shape, dtype=np.uint64, order="F")
  next_label = 0

  def oversegment_helper(skel, binimg, roi):
    nonlocal next_label
    nonlocal all_features

    segment_skel = skel
    if downsample > 0:
      segment_skel = skel.downsample(downsample)

    vertices = (segment_skel.vertices / anisotropy).round().astype(int)
    vertices -= roi.minpt

    field, feature_map = dijkstra3d.euclidean_distance_field(
      binimg, vertices, 
      anisotropy=anisotropy, 
      return_feature_map=True
    )
    del field

    add_property(skel, prop)

    # Fortran order efficient version of:
    # feature_map[binimg] += next_label

    flat_binary_image = binimg.ravel('F')
    flat_feature_map = feature_map.ravel('F')
    flat_feature_map[flat_binary_image] += next_label
    
    next_label += vertices.shape[0]
    all_features[roi.to_slices()] += feature_map

  # iterator is an iterable list of skeletons, not the shape iterator
  iterator = shape_iterator(
    all_labels, skeletons, fill_holes, in_place, progress, 
    oversegment_helper
  )

  all_features, mapping = fastremap.renumber(all_features)
  
  for skel in skeleton_list:
    vertices = (skel.vertices / anisotropy).round().astype(int)
    skel.segments = all_features[vertices[:,0], vertices[:,1], vertices[:,2]]

  return all_features, skeletons

def nearest_distance_to(a, b):
  """
  Generates the nearest_distances from a to b"
  Note that this will generate an intermediate
  matrix of size (A,B,3) which can be significant
  for large A and B.
  """
  a = np.asarray(a, dtype=np.float32)
  b = np.asarray(b, dtype=np.float32)

  if len(b) == 0:
    return np.full(len(a), np.inf)

  return np.linalg.norm(
    a[:,np.newaxis,:] - b[np.newaxis,:,:],
    axis=-1
  ).min(axis=-1)

def find_minimum_cross_section_by_spherical_sampling(
  binimg:np.ndarray, vert:np.ndarray,
  normal:np.ndarray, anisotropy:np.ndarray,
  segid:int, sampling_degrees:float,
) -> tuple[float, np.uint8]:
  """
  To be absolutely sure we are getting the least area,
  evaluate the point by rotating the normal around a sphere
  at a given sampling rate given in degrees.

  Note that the number of samples is given by:

  (180 / sampling_degrees)^2

  So e.g. if sampling_degrees is:

  sampling_degrees    |  number of tests
  --------------------|--------------------
     1                |    32,400
     2                |     8,100
     5                |     1,296
    10                |       324
    15                |       144
    20                |        81
    30                |        36
    45                |        16
  """
  all_thetas = np.deg2rad(np.arange(0.0, 180.0, sampling_degrees))
  all_phis = np.deg2rad(np.arange(0.0, 180.0, sampling_degrees))
  theta_grid, phi_grid = np.meshgrid(all_thetas, all_phis, indexing='ij')

  ct, st = np.cos(theta_grid.ravel()), np.sin(theta_grid.ravel())
  cp, sp = np.cos(phi_grid.ravel()), np.sin(phi_grid.ravel())

  # Set up orthonormal basis around the normal vector to avoid
  # accidentally performing idempotent rotations around e.g. Z
  n = normal / np.linalg.norm(normal)
  if abs(n[0]) < 0.9:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
  else:
    a = np.array([0.0, 1.0, 0.0], dtype=np.float32)
  u = np.cross(n, a); u /= np.linalg.norm(u)
  v = np.cross(n, u)

  # resultant = cos(theta) * n + sin(theta) * (cos(phi) * u + sin(phi) * v)
  resultants = ct[..., None] * n + st[..., None] * (cp[..., None] * u + sp[..., None] * v)

  areas = np.zeros([ len(resultants) ], dtype=np.float32)
  contacts = np.zeros([ len(resultants) ], dtype=np.uint8)

  for i, resultant in enumerate(resultants):
    areas[i], contacts[i] = xs3d.cross_sectional_area(
      binimg, vert, 
      resultant, anisotropy,
      return_contact=True,
      use_persistent_data=True,
      segid=segid,
    )

  i = np.argmin(areas)
  return (areas[i], contacts[i])

# From SO: https://stackoverflow.com/questions/14313510/how-to-calculate-rolling-moving-average-using-python-numpy-scipy
def moving_average(a:np.ndarray, n:int, mode:str = "reflect") -> np.ndarray:
  if n <= 0:
    raise ValueError(f"Window size ({n}), must be >= 1.")
  elif n == 1:
    return a

  if len(a) == 0:
    return a

  if a.ndim == 2:
    a = np.pad(a, [[n, n],[0,0]], mode=mode)
  else:
    a = np.pad(a, [n, n], mode=mode)

  ret = np.cumsum(a, dtype=float, axis=0)
  ret = (ret[n:] - ret[:-n])[:-n]
  ret /= float(n)
  return ret

