# ---
# jupyter:
#   jupytext:
#     default_cell_active: false
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6.dev0
#   kernelspec:
#     display_name: dolfinx-env (3.12.3)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Slab Dehydration

# %% [markdown]
# Having created a python class to evaluate the solid water content of different lithologies (bulk compositions) we now need to connect those thermodynamic calculations to the thermal calculations of our models.  To do this we will create another python class representing and meshing the slab.

# %% [markdown]
# ## Implementation
#
# We will create a mesh of the slab that divides the subslab region into quadrilateral cells.  These will be designed so that their sides are parallel and perpendicular to the cell surface.  This ensures that our slab solid velocity, $\vec{V}_s$ is parallel to two of the sides and we only need to worry about fluxes from updip and downdip of the cell.
#
# In each cell we will evaluate the temperature from our thermal model, $T$, and calculate the lithostatic pressure, $P_l$, at that point in the cell.  Using these, and an assumption about the bulk composition or lithology in each layer of the slab, we will be able to look up the solid water content, $c_s^\mathrm{H_2O}$, of the slab at that location using our `PerpleXGrid` class from the previous notebook.  Variations in this along the slab will tell us about the amount of water being released from the slab.
#
# ### Preamble
#
# Let's start by adding the path to the modules in the `python` folder to the system path.

# %% tags=["active-ipynb-py"]
import sys, os
basedir = ''
if "__file__" in globals(): basedir = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(basedir, os.path.pardir, os.path.pardir, 'python'))

# %% [markdown]
# And by importing all the required system modules.

# %% tags=["active-ipynb-py"]
import numpy as np
import math
import matplotlib as mpl
import matplotlib.pyplot as pl
import shapely.geometry as geo
import pyvista as pv
import pathlib
import hashlib
import zipfile
import requests
from dataclasses import dataclass
import itertools
import textwrap

# %% [markdown]
# As well as those we need from previous notebooks.

# %% tags=["active-ipynb-py"]
import fenics_sz.utils
from fenics_sz.sz_problems.sz_params import allsz_params
from fenics_sz.sz_problems.sz_slab import create_slab, plot_slab
from fenics_sz.fluid_release.perplex_grids import PerpleXGrid


# %% [markdown]
# We also set up an output folder.

# %%
# output_folder = pathlib.Path(os.path.join(basedir, "output"))
# output_folder.mkdir(exist_ok=True, parents=True)

# %% [markdown]
# ### `SlabMesh` Class
#
# We will start by setting up a dataclass to contain information about the slab mesh.  This contains information about the coordinates of the vertices, as well as the topology and structure of the cell edges.  It will be populated in the next class.

# %% tags=["active-ipynb-py"]
@dataclass
class SlabMesh:
    vertex_xys : np.typing.NDArray[np.float64] # vertex xy coordinates
    vertex_ss : np.typing.NDArray[np.float64]  # vertex s coordinates (along slab)
    vertex_qs : np.typing.NDArray[np.float64]  # vertex t coordinates (perpendicular to slab)
    cells : np.typing.NDArray[np.int_]         # cell topology
    layer_cell_inds : list                     # slab layer indices
    dof_xys : np.typing.NDArray[np.float64]    # xy coordinates of cell centroids
    cell_areas : np.typing.NDArray[np.float64] # cell areas (unused)


# %% [markdown]
# ### `SlabDehydration` Class
#
# Our next class is the `SlabDehydration` class that handles setting up the slab mesh in `SlabMesh` and interfacing with `PerpleXGrid` to look up the slab water content.
#
# This class has been designed to handle input from both the `SubductionProblem` class and temperatures loaded on pyvista grids. Below we use lazy instantiation to handle the evaluation of variables and optional keyword arguments.

# %% tags=["active-ipynb-py"]
class SlabDehydration:
    def __init__(self, sres : float, qres : float, 
                 layer_thicknesses : (list[np.float64] | np.typing.NDArray[np.float64]), 
                 layer_h2os : list[np.int_], 
                 layer_qres : (list[np.float64] | np.typing.NDArray[np.float64]) = None, 
                 sz = None, Tgrid = None, slab = None, 
                 zmin : float = 15.0, zmax : float = None,
                 coast_distance : float = None, sztype : str = None, 
                 lc_depth : float = None,
                 trench_length : float = None,
                 rhoc : float = None, rhom : float = None,  Vs : float = None,
                 Tname : str ='T', add_adiabat : bool =True):
        """
        A SlabDehydration class.

        Required parameters:
          * sres - resolution (in km) along the slab surface
          * qres - resolution (in km) perpendicular to the slab surface
          * layer_thicknesses - list of thicknesses for each layer, negative implies below the slab surface, positive means above the slab surface
          * layer_h2os - list of PerpleXGrid instances, must be of same length of layer_thicknesses

        Keyword parameters:
          * layer_qres - list of resolutions perpendicular to the slab surface by layer, overrides qres if supplied, qres is still used for any None entry
          * sz - subduction zone SubductionProblem class (if not supplied Tgrid and slab are required)
          * Tgrid - pyvista grid containing the temperature field (required if sz not supplied)
          * slab - slab spline describing the slab surface (required if sz not supplied)
          * zmin - minimum depth considered (defaults to 15km)
          * zmax - maximum depth considered (defaults to maximum depth available in sz or Tgrid)
          * coast_distance - coastal distance (required if sz not supplied)
          * sztype - subduction zone type (required if sz not supplied)
          * lc_depth - lower crustal depth (required if sz not supplied)
          * trench_length - length of trench parallel segment (require for water retention calculation)
          * rhoc - crustal density (default depends on sztype)
          * rhom - mantle density (default 3300 kg/m^3 if sz not supplied)
          * Vs - convergence speed (required if sz not supplied)
          * Tname - temperature field name in Tgrid (required if sz not supplied)
          * add_adiabat - add an adiabatic temperature to the temperature (default True)
        """

        # slab mesh resolutions
        self.sres = sres
        self.qres = qres

        # layer specifications:
        # - thicknesses
        self.layer_thicknesses = layer_thicknesses
        # - hydrations
        if len(layer_h2os) != len(layer_thicknesses):
            raise RuntimeError("Length of layer_h2os must match layer_thicknesses.")
        self.layer_h2os = layer_h2os
        # - resolutions (per layer)
        if layer_qres is not None:
            self.layer_qres = [layer_qres[t] if t < len(layer_qres) 
                                                    and layer_qres[t] is not None 
                                                else self.qres 
                                                for t in range(len(layer_thicknesses))]
        else:
            self.layer_qres = [self.qres]*len(layer_thicknesses)

        # subduction zone class
        self._sz = sz

        # pyvista temperature grid
        self._Tgrid = Tgrid
        # temperature field name in pyvista grid
        if not Tname in self.Tgrid.array_names:
            raise RuntimeError("Temperature field {:s} not found.  Please check Tname parameter.".format(Tname))
        self.Tname = Tname

        # the slab spline
        self._slab = slab

        # the minimum and maximum depths allowed to be considered
        self.zmin = zmin
        self.zmax = zmax

        # other parameters required if sz not supplied
        self._coast_distance = coast_distance
        self._sztype = sztype
        self._lc_depth = lc_depth
        self._trench_length = trench_length
        self._rhoc = rhoc
        self._rhom = rhom
        self._Vs = Vs

        # does the temperature field require an adiabat to be added?
        self.add_adiabat = add_adiabat

    @property
    def sz(self):
        """Return the SubductionProblem attribute."""
        if self._sz is None: raise RuntimeError("No sz supplied.")
        return self._sz

    @property
    def Tgrid(self):
        """Return the pyvista temperature grid."""
        if self._Tgrid is None:
            try:
                self._Tgrid = fenics_sz.utils.plot.grids_scalar(self.sz.T_i)[0]
            except RuntimeError:
                raise RuntimeError("Must supply Tgrid if sz not supplied.")
        return self._Tgrid

    @property
    def slab(self):
        """Return the slab spline."""
        if self._slab is None:
            try:
                self._slab = self.sz.geometry.slab_spline
            except RuntimeError:
                raise RuntimeError("Must supply slab if sz not supplied.")
        return self._slab

    @property
    def coast_distance(self):
        """Return the coastal distance."""
        if self._coast_distance is None: 
            try:
                self._coast_distance = self.sz.deltaxcoast
            except RuntimeError:
                raise RuntimeError("Must supply coast_distance if sz not supplied.")
        return self._coast_distance

    @property
    def sztype(self):
        """Return the sztype."""
        if self._sztype is None: 
            try:
                self._sztype = self.sz.sztype
            except RuntimeError:
                raise RuntimeError("Must supply sztype if sz not supplied.")
        return self._sztype

    @property
    def lc_depth(self):
        """Return the lower crustal depth."""
        if self._lc_depth is None: 
            try:
                self._lc_depth = self.sz.deltazc if self.sztype == "continental" else 7.0
            except RuntimeError:
                raise RuntimeError("Must supply lc_depth if sz not supplied and sztype is continental.")
        return self._lc_depth

    @property
    def trench_length(self):
        """Return the trench length."""
        if self._trench_length is None:
            raise RuntimeError("Must supply trench_length.")
        return self._trench_length

    @property
    def rhoc(self):
        """Return the crustal density."""
        if self._rhoc is None: 
            try:
                self._rhoc = self.sz.rhoc*self.sz.rho0 if self.sztype == "continental" else 3.0e3
            except RuntimeError:
                self._rhoc = 2750.0 if self.sztype == "continental" else 3.0e3
        return self._rhoc

    @property
    def rhom(self):
        """Return the mantle density."""
        if self._rhom is None:
            try:
                self._rhom = self.sz.rhom*self.sz.rho0
            except RuntimeError:
                self._rhom = 3300.0
        return self._rhom

    @property
    def Vs(self):
        """Return the convergence speed."""
        if self._Vs is None:
            try:
                self._Vs = self.sz.Vs
            except RuntimeError:
                raise RuntimeError("Must supply Vs if sz not supplied.")
        return self._Vs


# %% [markdown]
# Having handled the input arguments and class initialization we need to construct a mesh of the slab.  This is done by dividing the slab into quadrilaterals with sides parallel and perpendicular to the slab surface.  The resolution along the slab surface length is specified by `sres` while the resolution perpendicular to the slab surface is defined by `qres`.  The `layer_thicknesses` correspond to the boundaries to different lithologies and these are always represented in the mesh, regardless of the value of `qres`.
#
# We start by defining a helper function `_inds_in_domain` to define while points are within the bounds of our slab spline, `slab`.  We then define the `mesh` property function that uses lazy instantiation to construct the mesh on its first call.

# %% tags=["active-ipynb-py"]
class SlabDehydration(SlabDehydration):
    def _inds_in_domain(self, coords):
        """An internal helper function that determines if the supplied coords are within the slab spline bounding box."""
        # FIXME: this logic could be improved to take into account the bathymetry etc
        below_trench = (coords[:,0] > self.slab.x[0]) & (coords[:,1] < self.slab.y[0])
        valid_ind_0 = np.argmax(below_trench) if np.any(below_trench) else None
        above_base = (coords[:,0] < self.slab.x[-1]) & (coords[:,1] > self.slab.y[-1])
        valid_ind_f = len(coords) - np.argmax(above_base[::-1]) if np.any(above_base) else None
        return valid_ind_0, valid_ind_f
    
    @property
    def mesh(self):
        """The slab mesh.  Returns a SlabMesh object containing the tesselation of the slab."""
        if not hasattr(self, '_mesh') or self._mesh is None:
            # work out initial slab coordinates
            xmin = self.slab.intersecty(-self.zmin)[0]
            umin = self.slab.x2delu(xmin)
            umax = 1.0
            if self.zmax is not None and self.zmax < -self.slab.y[-1]:
                xmax = self.slab.intersecty(-self.zmax)[0]
                umax = self.slab.x2dely(xmax)
            slab_vertex_us = np.arange(umin, umax, self.sres/self.slab.length)
            slab_vertex_xys = np.asarray([self.slab(u) for u in slab_vertex_us])

            # work out slab vertex normal
            slab_vertex_normals = np.stack([-self.slab.cs(slab_vertex_xys[:,0], nu=1), 
                                            np.ones_like(slab_vertex_us)], axis=1)
            slab_vertex_normmags = np.sqrt(np.sum(slab_vertex_normals**2, axis=1))
            slab_vertex_normals = (slab_vertex_normals.T/slab_vertex_normmags).T

            # accumulate the offsets from layers above, at and below the slab (and reverse the list - base first)
            offsets = (list(itertools.accumulate([t for t in self.layer_thicknesses if t > 0])) + \
                       [0.0] + \
                       list(itertools.accumulate([t for t in self.layer_thicknesses if t < 0])))[::-1]
            # find the valid range of coordinates based on the basal (and top if offset) layer
            base_vertex_xys = slab_vertex_xys+offsets[0]*slab_vertex_normals
            valid_vertex_ind_0, valid_vertex_ind_f = self._inds_in_domain(base_vertex_xys)
            if offsets[-1] > 0.0:
                top_ind_0, top_ind_f = self._inds_in_domain(slab_vertex_xys+offsets[-1]*slab_vertex_normals)
                valid_vertex_ind_0 = max(valid_vertex_ind_0, top_ind_0)
                valid_vertex_ind_f = min(valid_vertex_ind_f, top_ind_f)

            # restrict the vertex coordinates to the valid values
            slab_vertex_xys = slab_vertex_xys[valid_vertex_ind_0:valid_vertex_ind_f,:]
            slab_vertex_normals = slab_vertex_normals[valid_vertex_ind_0:valid_vertex_ind_f,:]
            base_vertex_xys = base_vertex_xys[valid_vertex_ind_0:valid_vertex_ind_f,:]

            # work out the dimensions of our grid
            num_valid_us = len(slab_vertex_xys)
            num_outer_layers = len(self.layer_thicknesses)
            # we fill in nums_sub_layers from top to bottom to match layer_h2os and other user input
            # and will reverse access it in the assembly loop
            nums_sub_layers = [math.ceil(abs(thickness)/qres) 
                               for thickness, qres in zip(self.layer_thicknesses, self.layer_qres)]
            total_layers = sum(nums_sub_layers)

            # pre-allocate memory for the full coordinate system and the cells
            vertex_xys = np.empty(((total_layers+1)*num_valid_us, 2))
            vertex_xys[:num_valid_us,:] = base_vertex_xys
            cells = np.empty((total_layers*(num_valid_us-1), 4), dtype=np.int32)
            # we set up in layer_cell_inds from top to bottom to match layer_h2os and other user input
            layer_cell_inds = [np.empty((num_sub_layers, num_valid_us-1), dtype=np.int32) for num_sub_layers in nums_sub_layers]
            dof_xys = np.empty((total_layers*(num_valid_us-1), 2))
            # memory for cell areas
            cell_areas = np.empty(total_layers*(num_valid_us-1))

            # set up orthogonal slab coordinate system
            vertex_ss = slab_vertex_us[valid_vertex_ind_0:valid_vertex_ind_f]*self.slab.length
            vertex_ss = vertex_ss - vertex_ss[0]
            vertex_qs = np.empty(total_layers + 1)
            # note that this is bottom to top
            vertex_qs[0] = offsets[0]
            # tangent angles (used in calculation of area)
            slab_vertex_thetas = np.arctan(self.slab.cs(slab_vertex_xys[:,0], nu=1))

            layer_ind = 0
            for l, offset in enumerate(offsets[1:]):
                prev_offset = offsets[l]
                # the number of sublayers based on the layer thickness and resolution
                num_sub_layers = nums_sub_layers[num_outer_layers-1-l]
                sub_offsets = np.linspace(prev_offset, offset, num=num_sub_layers+1)
                # loop over the sub layers
                for sl, sub_offset in enumerate(sub_offsets[1:]):
                    prev_sub_offset = sub_offsets[sl]
                    sub_thickness = sub_offset - prev_sub_offset
                    # work out coordinates...
                    vertex_ind = (layer_ind + 1)*num_valid_us
                    current_vertex_inds = np.arange(vertex_ind, vertex_ind+num_valid_us, dtype=np.int32)
                    # in xy space
                    vertex_xys[current_vertex_inds,:] = slab_vertex_xys + sub_offset*slab_vertex_normals
                    # and q space
                    vertex_qs[layer_ind + 1] = sub_offset
                    # work out cells
                    for i in range(num_valid_us-1):
                        # lower left, lower right, upper right, upper left
                        cell = [
                                (layer_ind)*num_valid_us + i,   (layer_ind)*num_valid_us + i + 1,
                                (layer_ind + 1)*num_valid_us + i + 1, (layer_ind + 1)*num_valid_us + i
                               ]
                        cells[layer_ind*(num_valid_us-1) + i, :] = cell
                        # work out dof xys (here the centroids of the cells)
                        centroid = geo.Polygon(vertex_xys[cell,:]).centroid
                        dof_xys[layer_ind*(num_valid_us-1) + i, :] = [centroid.x, centroid.y]
                    # indices of cells we've just added
                    current_cell_inds = np.arange(layer_ind*(num_valid_us-1), (layer_ind+1)*(num_valid_us-1), dtype=np.int32)
                    # work out cell areas
                    cell_areas[current_cell_inds] = sub_thickness*(vertex_ss[1:]-vertex_ss[:-1]) - 0.5*(sub_offset**2 - prev_sub_offset**2)*(slab_vertex_thetas[1:] - slab_vertex_thetas[:-1])
                    # we fill in layer_cell_inds from top to bottom to match layer_h2os and other user input
                    layer_cell_inds[num_outer_layers-1-l][num_sub_layers-1-sl,:] = current_cell_inds
                    layer_ind += 1

            self._mesh = SlabMesh(vertex_xys=vertex_xys, vertex_ss=vertex_ss, vertex_qs=vertex_qs, 
                                  cells=cells, layer_cell_inds=layer_cell_inds, dof_xys=dof_xys, cell_areas=cell_areas)
            # NOTE: during construction we reversed layer_cell_inds to be in the same 
            # order as layer_h2os above (i.e. it goes from top to bottom, while 
            # everything else is natively ordered from bottom to top but this should 
            # be OK as the other things should be accesses through layer_cell_inds)
        return self._mesh



# %% [markdown]
# Having defined our `SlabMesh` we want to work out the temperature (from `Tgrid`) and lithostatic pressure in each cell of the mesh.

# %% tags=["active-ipynb-py"]
class SlabDehydration(SlabDehydration):
    def zsurface(self, x):
        """Return the topographic surface above a series of x coordinates.
        
        Parameters:
          * x - an array of x coordinates at which the topography should be evaluated."""
        return np.minimum(np.maximum(-self.slab.y[0]*(1.0 - x/max(self.coast_distance, np.finfo(float).eps)), 
                                     0.0), 
                          -self.slab.y[0])

    @property
    def adiabat_Ts(self):
        """Return the adiabatic temperature at the degrees of freedom of the slab mesh."""
        if getattr(self, '_adiabat_Ts', None) is None:
            self._adiabat_Ts = -0.3*(self.mesh.dof_xys[:,1]+self.zsurface(self.mesh.dof_xys[:,0]))
        return self._adiabat_Ts

    @property
    def Ts(self):
        """Return the temperature (from Tgrid with an optional adiabat added) at the degrees of freedom of the slab mesh."""
        if not hasattr(self, '_Ts') or self._Ts is None:
            points = pv.PolyData(np.concatenate([self.mesh.dof_xys, np.zeros((self.mesh.dof_xys.shape[0],1))], axis=1))
            self._Ts = points.sample(self.Tgrid)[self.Tname]
            if self.add_adiabat: self._Ts += self.adiabat_Ts
        return self._Ts

    @property
    def Ps(self):
        """Return the lithostatic pressrure at the degrees of freedom of the slab mesh."""
        if not hasattr(self, '_Ps') or self._Ps is None:
            rhow = 1000.0 # water density, kg/m^3
            g = 9.81 # gravity magnitude, m/s^2
            # depth of the slab above the dofs
            zslab = np.asarray([-self.slab.intersectx(x)[1] for x in self.mesh.dof_xys[:,0]])
            # depth of surface above the dofs
            zsurface = self.zsurface(self.mesh.dof_xys[:,0])
            self._Ps = (rhow*zsurface + 
                        # ^- contribution of water
                        self.rhoc*(np.minimum(self.lc_depth, zslab)-zsurface) + 
                        # ^- contribution of crust
                        self.rhom*(np.maximum(0.0, zslab-self.lc_depth)) + 
                        # ^- contribution of overriding mantle above slab
                        self.rhom*(-self.mesh.dof_xys[:,1]-zslab))*g/1.e6 
                        # ^- contribution of subducting slab 
                        # (subtracts contribution if above slab 
                        #  so only valid if rhom is used in slab as well as mantle)
        return self._Ps


# %% [markdown]
# Having set up the evaluation of the temperature and lithostatic pressure we can evaluate the bound water, $c_s^\mathrm{H_2O}$, in each layer (lithology/bulk composition) of the slab.  
#
# This is done though the `PerpleXGrid`s in `layer_h2os` using pre-computed lookup tables of the bound water.  These grids assume a constant bulk composition but we are assuming here that release fluid is instantaneously removed from the system ($\phi \rightarrow 0$).  We therefore cap the $c_s^\mathrm{H_2O}$ predicted by `PerpleXGrid` along each layer to account for the water available diminishing due to dehydration updip in the slab.

# %% tags=["active-ipynb-py"]
class SlabDehydration(SlabDehydration):
    @property
    def max_c_s_H2O(self):
        """Return the maximum amount of bound water fraction predicted in each slab mesh cell."""
        if not hasattr(self, '_max_c_s_H2O') or self._max_c_s_H2O is None:
            self._max_c_s_H2O = np.empty(self.mesh.cells.shape[0])
            for cell_inds, h2ogrid in zip(self.mesh.layer_cell_inds, self.layer_h2os):
                cell_inds_f = cell_inds.flatten()
                self._max_c_s_H2O[cell_inds_f] = h2ogrid.eval(self.Ps[cell_inds_f], self.Ts[cell_inds_f])['c_s_H2O']/100.0
        return self._max_c_s_H2O
    
    @property
    def c_s_H2Os(self):
        """Return the amount of bound water fraction predicted in each slab mesh cell, capped by dehydration from updip cells."""
        if not hasattr(self, '_c_s_H2Os') or self._c_s_H2Os is None:
            self._c_s_H2Os = np.empty(self.mesh.cells.shape[0])
            for cell_inds in self.mesh.layer_cell_inds:
                self._c_s_H2Os[cell_inds] = np.minimum.accumulate(self.max_c_s_H2O[cell_inds], axis=1)
        return self._c_s_H2Os


# %% [markdown]
# With $c_s^\mathrm{H_2O}$ available we can now calculate the fluid production rate, $\Gamma^k$,
# \begin{equation}
# \Gamma^\mathrm{H_2O} = -\nabla\cdot\left(\rho_s\vec{V}_s c_s^\mathrm{H_2O}\right)
# \end{equation}
#
# We treat the amount of bound water as a constant in each cell (a finite volume approximation) and integrate over the cell so that
# \begin{equation}
# \int_{\Omega_i} \Gamma^\mathrm{H_2O} = f_{\partial\Omega_\mathrm{i}} - f_{\partial\Omega_\mathrm{i-1}}
# \end{equation}
# where $f_{\partial\Omega_\mathrm{i-1}}$ and $f_{\partial\Omega_\mathrm{i}}$ are the updip and downdip flux into and out of the cell, $\Omega_i$, repectively
# \begin{equation}
# f_{\partial\Omega_i} = \int_{\partial\Omega_i}\rho_s V_s c_s^\mathrm{H_2O}(T_i, P_{l,i}; c_{b,i}^k) = \Delta q_i \rho_s V_s c_{s,i}^\mathrm{H_2O}
# \end{equation}
# where $\Delta q_i$ in this section refers to the layer thickness of cell $i$ and $c_{s,i}^\mathrm{H_2O} = c_s^\mathrm{H_2O}(T_i, P_{l,i}; c_{b,i}^k)$. is the solid water content evaluated in the cell above using the temperature, $T_i$, and lithostatic pressure, $P_{l,i}$, in cell $\Omega_i$ with bulk composition $c_{b,i}^k$.
#
# Note that the fluxes across the edges above and below the cell are zero by construction as the flow $\vec{V}_s$ is assumed parallel to them.  $\vec{V}_s$ therefore reduces to a scalar in the calculation of $f_{\partial\Omega_i}$.
#
# Below we calculate the downdip flux, $f_{\partial\Omega_i}$, in each cell in `c_s_H2O_fluxes` and then, using this, the cell integrated free fluid source, $\int_{\Omega_i}\Gamma^\mathrm{H_2O}$ in `free_H2O_sources`.  The source is assumed to be 0 in the most updip cell.

# %% tags=["active-ipynb-py"]
class SlabDehydration(SlabDehydration):
    @property
    def c_s_H2O_fluxes(self):
        """Return the downdip flux of bound water for each cell in the mesh."""
        if not hasattr(self, '_c_s_H2O_fluxes') or self._c_s_H2O_fluxes is None:
            self._c_s_H2O_fluxes = np.empty(self.mesh.cells.shape[0])
            # basing the flux off the thickness alone is valid for both
            # a slab normal coordinate system and a vertical cell boundary
            # system
            thicknesses = (self.mesh.vertex_qs[1:]-self.mesh.vertex_qs[:-1])[::-1]
            # thicknesses has to be reversed to match the top to bottom ordered of layer_cell_inds
            i = 0
            for cell_inds in self.mesh.layer_cell_inds:
                for sub_cell_inds in cell_inds:
                    self._c_s_H2O_fluxes[sub_cell_inds] = self.c_s_H2Os[sub_cell_inds]*thicknesses[i]*self.rhom*self.Vs
                    i += 1
        return self._c_s_H2O_fluxes

    @property
    def free_H2O_sources(self):
        """Return the source of free aqeous fluid for each cell in the slab mesh."""
        if not hasattr(self, '_free_H2O_sources') or self._free_H2O_sources is None:
            # we set this to zero as we assume that the first entry is always 0
            # i.e. that the flux out of our first cell exactly matches the flux in
            self._free_H2O_sources = np.zeros(self.mesh.cells.shape[0])
            for cell_inds in self.mesh.layer_cell_inds:
                for sub_cell_inds in cell_inds:
                    self._free_H2O_sources[sub_cell_inds[1:]] = self.c_s_H2O_fluxes[sub_cell_inds[:-1]] - self.c_s_H2O_fluxes[sub_cell_inds[1:]]
        return self._free_H2O_sources


# %% [markdown]
# The calculation of $\int_{\Omega_i}\Gamma^\mathrm{H_2O}$ can be used to evaluate the cumulative production of water by integrating along each layer of the slab (in `layer_cumulative_free_H2O_sources`).  Integrating this vertically as well gives the total water source in the slab (in `total_cumulative_free_H2O_source` and `total_vertical_cumulative_free_H2O_source`).  We can also calculate what our conservation errors were in this calculation (in `conservation_errors`, which should produce 0 to machine precision owing to the finite volume flux formulation we employed) and calculate the amount of water retained in the slab based on the difference in flux between the most downdip and most updip cell (assuming zero conservation error in `water_retention`).

# %% tags=["active-ipynb-py"]
class SlabDehydration(SlabDehydration):
    @property
    def layer_cumulative_free_H2O_sources(self):
        """Sum the integrated water source along each layer of the slab to calculate the cumulative fluid production.  Return a grid of cumulative water sources."""
        if not hasattr(self, '_layer_cumulative_free_H2O_sources') or self._layer_cumulative_free_H2O_sources is None:
            self._layer_cumulative_free_H2O_sources = np.empty(self.mesh.cells.shape[0])
            for cell_inds in self.mesh.layer_cell_inds:
                self._layer_cumulative_free_H2O_sources[cell_inds] = np.cumsum(self.free_H2O_sources[cell_inds], axis=1)
        return self._layer_cumulative_free_H2O_sources

    @property
    def total_cumulative_free_H2O_source(self):
        """Sum the integrated water source along the horizontal coordinate to calculate the total cumulative fluid production (not by layer).  Return a tuple of (depth, total cumulative water source)."""
        if not hasattr(self, '_total_cumulative_free_H2O_source') or self._total_cumulative_free_H2O_source is None:
            indices = np.argsort(-self.mesh.dof_xys[:,1])
            self._total_cumulative_free_H2O_source = (self.mesh.dof_xys[indices,1], 
                                                      np.cumsum(self.free_H2O_sources[indices]))
        return self._total_cumulative_free_H2O_source
    
    @property
    def total_vertical_cumulative_free_H2O_source(self):
        """Sum the integrated water source along the vertical coordinate to calculate the total cumulative fluid production (not by layer). Return a tuple of (depth, total vertical cumulative water source)."""
        if getattr(self, '_total_vertical_cumulative_free_H2O_source', None) is None:
            slaby = np.asarray([self.slab.intersectx(x)[1] for x in self.mesh.dof_xys[:,0]])
            indices = np.argsort(-slaby)
            self._total_vertical_cumulative_free_H2O_source = (slaby[indices], 
                                                               np.cumsum(self.free_H2O_sources[indices]))
        return self._total_vertical_cumulative_free_H2O_source

    @property
    def conservation_errors(self):
        """Calculate the conservation errors (should be zero to machine precision)."""
        if not hasattr(self, '_conservation_errors') or self._conservation_errors is None:
            self._conservation_errors = [np.empty((len(cell_inds))) for cell_inds in self.mesh.layer_cell_inds]
            for l, cell_inds in enumerate(self.mesh.layer_cell_inds):
                for s, sub_cell_inds in enumerate(cell_inds):
                    self._conservation_errors[l][s] = (self.c_s_H2O_fluxes[sub_cell_inds[0]] - \
                                                       self.free_H2O_sources[sub_cell_inds].sum() - \
                                                       self.c_s_H2O_fluxes[sub_cell_inds[-1]])/\
                                                          max(self.c_s_H2O_fluxes[sub_cell_inds[0]], np.finfo(float).eps)
        return self._conservation_errors
    
    @property
    def water_retention(self):
        """Calculate the water retention."""
        if not hasattr(self, '_water_retention') or self._water_retention is None:
            self._water_retention = sum([self.c_s_H2O_fluxes[sub_cell_inds[-1]] for cell_inds in self.mesh.layer_cell_inds for sub_cell_inds in cell_inds])*self.trench_length
        return self._water_retention



# %% [markdown]
# Finally it is useful to be able to plot our results so we include several plotting routines in the class.

# %% tags=["active-ipynb-py"]
class SlabDehydration(SlabDehydration):
    def plot_xy(self, ax, C=None, **mpl_kwargs):
        """Plot C (if provided) in xy Cartesian space."""
        nvq = len(self.mesh.vertex_qs)
        nvs = len(self.mesh.vertex_ss)
        X = self.mesh.vertex_xys[:,0].reshape((nvq, nvs))
        Y = self.mesh.vertex_xys[:,1].reshape((nvq, nvs))
        return self.plot(ax, X, Y, C=C, **mpl_kwargs)

    def plot_outline_xy(self, ax, **mpl_kwargs):
        """Plot the outline of the slab model xy Cartesian space."""
        nvq = len(self.mesh.vertex_qs)
        nvs = len(self.mesh.vertex_ss)
        X = self.mesh.vertex_xys[:,0].reshape((nvq, nvs))
        Y = self.mesh.vertex_xys[:,1].reshape((nvq, nvs))
        Xo = np.concatenate([X[0,:], X[1:,-1], X[-1,-2::-1], X[-2::-1,0]])
        Yo = np.concatenate([Y[0,:], Y[1:,-1], Y[-1,-2::-1], Y[-2::-1,0]])
        mpl_kwargs.setdefault('color', 'k')
        mpl_kwargs.setdefault('lw', 0.5)
        return ax.plot(Xo, Yo, **mpl_kwargs)
    
    def plot_sq(self, ax, C=None, **mpl_kwargs):
        """Plot C (if provided) in slab parallel and perpendicular coordinates (sq space)"""
        coords = np.empty_like(self.mesh.vertex_xys)
        S, T = np.meshgrid(self.mesh.vertex_ss, self.mesh.vertex_qs)
        return self.plot(ax, S, T, C=C, **mpl_kwargs)
        
    def plot(self, ax, X, Y, C=None, **mpl_kwargs):
        """Generic plotting routine given XY coordinate system."""
        if C is None: 
            C = np.zeros((Y.shape[0] - 1, X.shape[1] - 1))
        if isinstance(C, np.ndarray) and len(C.shape) == 1:
            C = C.reshape((Y.shape[0]-1, X.shape[1]-1))
        pcm = ax.pcolormesh(X, Y, C, **mpl_kwargs)
        return pcm

# %% [markdown]
# ## Demonstration
#
# First we download some previous thermal models from [Wilson & van Keken, PEPS, 2023 (II)](http://dx.doi.org/10.1186/s40645-023-00588-6).

# %%
# zipfilename = pathlib.Path(os.path.join(basedir, os.path.pardir, os.path.pardir, "data", "vankeken_wilson_peps_2023_TF_lowres_minimal.zip"))
# if not zipfilename.is_file():
#     zipfileurl = 'https://zenodo.org/records/13234021/files/vankeken_wilson_peps_2023_TF_lowres_minimal.zip'
#     r = requests.get(zipfileurl, allow_redirects=True)
#     open(zipfilename, 'wb').write(r.content)
# assert hashlib.md5(open(zipfilename, 'rb').read()).hexdigest() == 'a8eca6220f9bee091e41a680d502fe0d'

# %% [markdown]
# We select some examples from the suite to calculate the fluid dehydration from and examine.  The available SZ names are:

# %%
# sznames_all = list(allsz_params.keys())
# ncols = 3
# nrows = math.ceil(len(sznames_all)/ncols)
# width = max(len(szname) for szname in sznames_all) + 2
# # fill columns top to bottom so the names read down each column in order
# for r in range(nrows):
#     print("".join(f"{sznames_all[c*nrows + r]:<{width}}" 
#                   for c in range(ncols) if c*nrows + r < len(sznames_all)))

# %% [markdown]
# By default we select two to examine and set up a `SlabDehydration` model for each assuming the example lithologies provided by Geoff Abers (pers comm., 2025) as used in [Abers et al., Geosphere, 2020](https://doi.org/10.1130/GES02278.1).

# %%
# sznames = ['01_Alaska_Peninsula', '04_Cascadia']
#
# szdata = {szname:{} for szname in sznames}
#
# resscale = 1.0  # unused resolution of slab spline
# sres = 1.0      # slab mesh resolution along slab length
# qres = 0.5      # slab mesh resolution perpendicular to slab surface
#
# dmm_thickness = 2.0
# # negative number implies below slab, positive implies above it
# layer_thicknesses = [
#                  0.0,            # sediments (depends on subudction zone)
#                  -0.3,           # upper volcanics
#                  -0.3,           # lower volcanics
#                  -1.4,           # dikes
#                  -5.0,           # gabbro
#                  -dmm_thickness  # subslab mantle
#                 ]
#
#
# layer_names = [None, # sediment type (depends on subduction zone)
#                'upvolc_25', 
#                'lovolc_25', 
#                'dike_25', 
#                'gabbro_25', 
#                'DMMdamp_25']
#
# data_folder = os.path.join(basedir, os.pardir, "data", "perple_x_v7.1.9", 'abers_25')
# layer_h2os = [PerpleXGrid(csv_file=os.path.join(data_folder, basename+'_h2o.csv')) if basename is not None else None for basename in layer_names]
#
# for szname in sznames:
#     szdict = allsz_params[szname]
#     # slab spline
#     slabspline = create_slab(szdict['xs'], szdict['ys'], resscale, szdict['lc_depth'])
#
#     # open up the correct vtu file
#     tffilename = os.path.join('vankeken_wilson_peps_2023_TF_lowres_minimal', 'sz_suite_td', szdict['dirname']+'_minres_2.00_cfl_2.00.vtu')
#     tffilepath = os.path.join(basedir, os.path.pardir, os.path.pardir, 'data')
#     with zipfile.ZipFile(zipfilename, 'r') as z:
#         z.extract(tffilename, path=tffilepath)
#     tfgrid = pv.get_reader(os.path.join(tffilepath, tffilename)).read()
#
#     # set up sediment layer (thickness and lithology)
#     layer_thicknesses[0] = -szdict['z15']
#     layer_h2os[0] = PerpleXGrid(csv_file=os.path.join(data_folder, szdict['sed_type']+'_h2o.csv'))
#
#     # slab model
#     slabmodel = SlabDehydration(sres, qres, 
#                                 layer_thicknesses, layer_h2os,
#                                 slab=slabspline, Tgrid=tfgrid, 
#                                 Tname='Temperature::PotentialTemperature', 
#                                 coast_distance=szdict['coast_distance'], 
#                                 sztype=szdict['sztype'], 
#                                 lc_depth=szdict['lc_depth'], 
#                                 trench_length=szdict['trench_length'], 
#                                 Vs=szdict['Vs'])
#
#     szdata[szname]['slabmodel'] = slabmodel

# %% [markdown]
# ### Plot
#
# Having instantiated the slab dehydration models we now plot the underlying thermal models, highlighting the slab area we will be modeling the fluid in.

# %%
# nszs = len(sznames)
# fig, axs = pl.subplots(1, nszs+1,
#                        figsize=(5.5, 1.0*nszs+0.5), 
#                        layout='constrained', sharex=False, sharey=False, 
#                        width_ratios=[1]*nszs + [0.05])
# # last column is reserved for the shared colorbar
# cax = axs[-1]
# axs = axs[:-1]
# for ax in axs[1:]:
#     ax.sharey(axs[0])
#     ax.tick_params(labelleft=False)
#
# # shared temperature range across all subduction zones
# cmap = 'coolwarm'
# Tranges = np.asarray([szdata[szname]['slabmodel'].Tgrid.get_data_range() for szname in sznames])
# Tnorm = mpl.colors.Normalize(vmin=Tranges[:,0].min(), vmax=Tranges[:,1].max())
#
# for s, szname in enumerate(sznames):
#     num, label = szname.split('_', 1)
#     label = f"{int(num)} {label.replace('_', ' ')}"
#     ax = axs[s]
#     slabmodel = szdata[szname]['slabmodel']
#     ax = fenics_sz.utils.plot.mpl_plot_pv_scalar(slabmodel.Tgrid, ax, cmap=cmap, norm=Tnorm)
#     slabmodel.plot_outline_xy(ax)
#     ax.set_title(label)
#     ax.set_xlabel(r'$x$ (km)')
# axs[0].set_ylabel(r'$y$ (km)')
#
# fig.colorbar(mpl.cm.ScalarMappable(norm=Tnorm, cmap=cmap), cax=cax, label=r'$T$ ($^\circ$C)')
#
# fig.savefig(output_folder / 'example_slab_mesh_outlines_on_T.png', dpi=400)
# fig.show()

# %% [markdown]
# Furthermore we can plot the slab solid water content and fluid production rate in slab parallel, $s$, and perpendicular, $t$, coordinates.

# %%
# nszs = len(sznames)
# # fields to plot in each column: (slabmodel attribute, colorbar label, scale, cmap, log scale?)
# fields = [('c_s_H2Os', r'$c_s^{\mathrm{H_2O}}$ (wt%)', 100, 'Blues', False), 
#           ('free_H2O_sources', r'free H$_2$O source (Tg/Myr/m)', 1.e-3, 'GnBu', True)]
# # number of decades shown below the maximum on log scale colorbars
# log_decades = 4
# ncols = len(fields)
# fig, axs = pl.subplots(nszs+1, ncols, 
#                        figsize=(ncols*5.5, 1.0*nszs+1.1), 
#                        layout='constrained', sharex=False, sharey=False, 
#                        height_ratios=[1]*nszs + [0.08], squeeze=False)
# # last row is reserved for the shared colorbars (one per column)
# caxs = axs[-1,:]
# axs = axs[:-1,:]
# for r in range(nszs):
#     for c in range(ncols):
#         if (r, c) != (0, 0):
#             axs[r,c].sharex(axs[0,0])
#             axs[r,c].sharey(axs[0,0])
#         if r < nszs-1: axs[r,c].tick_params(labelbottom=False)
#         if c > 0: axs[r,c].tick_params(labelleft=False)
#
# for c, (field, cblabel, scale, cmap, logscale) in enumerate(fields):
#     # shared range across all subduction zones in this column
#     vmin = min(getattr(szdata[szname]['slabmodel'], field).min()*scale for szname in sznames)
#     vmax = max(getattr(szdata[szname]['slabmodel'], field).max()*scale for szname in sznames)
#     extend = 'neither'
#     if logscale:
#         # log scale can't show zeros so limit the range to log_decades below the maximum
#         # and draw anything smaller (including zeros, which are masked as bad) in the lowest color
#         norm = mpl.colors.LogNorm(vmin=vmax*10**(-log_decades), vmax=vmax)
#         cmap = mpl.colormaps[cmap]
#         cmap = cmap.with_extremes(under=cmap(0), bad=cmap(0))
#         extend = 'min'
#     else:
#         norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
#
#     for s, szname in enumerate(sznames):
#         num, label = szname.split('_', 1)
#         label = f"{int(num)} {label.replace('_', ' ')}"
#         ax = axs[s,c]
#         slabmodel = szdata[szname]['slabmodel']
#         slabmodel.plot_sq(ax, C=getattr(slabmodel, field)*scale, cmap=cmap, norm=norm, edgecolor='none')
#         # x axis is shared but draw the right hand border (and trim the top) where this slab's data ends
#         smin, smax = slabmodel.mesh.vertex_ss[0], slabmodel.mesh.vertex_ss[-1]
#         ax.spines['right'].set_position(('data', smax))
#         ax.spines['top'].set_bounds(smin, smax)
#         if c == 0: 
#             ax.set_ylabel(r'$q$ (km)')
#             # label the row with the subduction zone name, rotated, to the left of the y axis label
#             ax.annotate(textwrap.fill(label, 12), xy=(0, 0.5), xycoords=ax.yaxis.label, 
#                         xytext=(-4, 0), textcoords='offset points', 
#                         ha='right', va='center', rotation=90, multialignment='center')
#     axs[-1,c].set_xlabel(r'$s$ (km)')
#
#     fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=caxs[c], 
#                  orientation='horizontal', label=cblabel, extend=extend)
#
# fig.savefig(output_folder / 'c_s_H2O_water_source.png', dpi=400)
# fig.show()

# %% [markdown]
# Having developed a tool for modeling fluid dehydration in the slab we will [next](./5.2d_global_release_lookup.ipynb) apply it to the full global suite of subduction zone models to examine the predicted slab water loss around the globe.
