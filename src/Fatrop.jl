# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module Fatrop

import Fatrop_jll
import MathOptInterface as MOI
import blasfeo_jll

const libfatrop = Fatrop_jll.libfatrop

include("C_wrapper.jl")
include("structure.jl")
include("MOI_wrapper.jl")

end # module Fatrop
