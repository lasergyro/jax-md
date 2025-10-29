# Copyright 2019 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import jax
from jax.tree import map as tree_map

setattr(jax,'tree_map',tree_map)

from jax_md import (
  dataclasses,
  elasticity,
  energy,
  interpolate,
  io,
  minimize,
  nn,
  partition,
  rigid_body,
  simulate,
  smap,
  space,
  util,
)

try:
  # Attempt to load colab_tools if IPython is installed.
  from jax_md import colab_tools
except:
  pass
