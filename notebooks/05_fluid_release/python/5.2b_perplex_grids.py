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
# # Fluid Lookup Grids
#
# As discussed in the [previous notebook](./5.2a_lookup_intro.ipynb), in order to evaluate the fluid production rate, $\Gamma^k$, according to
# \begin{equation}
# \Gamma^k = -\nabla\cdot\left(\rho_s\vec{V}_s c_s^k\right)
# \end{equation}
# we need to use thermodynamic models to constrain the solid composition, $c_s^k$,
# \begin{equation}
# c_s^k = c_s^k(T, P_l; c_b^k)
# \end{equation}
# as a function of temperature, $T$, and lithostatic pressure, $P_l$, given some bulk composition, $c_b^k$.
#
# Here we use Perple_X to generate pseudosections of $c_s^\mathrm{H_2O}(T, P_l; c_b^k)$.

# %% [markdown]
# ## Implementation
#
# We will implement a class to calculate $c_s^\mathrm{H_2O}$ as a function of temperature and pressure.  As this calculation is at a fixed bulk composition we will use a lookup table approach, precalculating the values of $c_s^\mathrm{H_2O}$ and then interpolating them to the requested temperature and pressure.  The precalculation will be done using a subprocess call to Perple_X but as this is a time-consuming process we will also allow the lookup table to be loaded from a pre-computed file.

# %% [markdown]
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
import pandas as pd
import numpy as np
import scipy as sp
import matplotlib.pyplot as pl
import subprocess
import pathlib
import tempfile
import shutil
import re
import json
import hashlib
import zipfile
import requests
import pyvista as pv

# %% [markdown]
# As well as those we need from previous notebooks.

# %% tags=["active-ipynb-py"]
from fenics_sz.sz_problems.sz_params import allsz_params
from fenics_sz.sz_problems.sz_slab import create_slab

# %% [markdown]
# We also set up an output folder and, as Perple_X needs to write files to disk between its different steps, a work folder.

# %% tags=["active-ipynb-py"]
output_folder = pathlib.Path(os.path.join(basedir, "output"))
output_folder.mkdir(exist_ok=True, parents=True)
work_folder = pathlib.Path(os.path.join(os.getcwd(), "work"))
work_folder.mkdir(exist_ok=True, parents=True)


# %% [markdown]
# ### `PerpleXGrid` Class
#
# We start by setting up a class that takes in a base name via `basename`, the bulk composition through the `component_masses` dictionary keyword argument, phases that should be excluded via the `excluded_phases` list and the phase solution models we are modeling via `solution_models`.  These are only used if a pre-computed CSV filename isn't supplied via `csv_file`, otherwise Perple_X will be invoked to calculate the pseudosection.  We default to using version 7.1.9 of Perple_X but include a `version` keyword argument to allow this to be adjusted in the future.

# %% tags=["active-ipynb-py"]
class PerpleXGrid:
    def __init__(self, basename : str = None, 
                 component_masses : dict = None, excluded_phases : list = None,
                 solution_models : list = None,
                 csv_file : str = None, version : str ='7.1.9',
                 clean_tmp_folder : bool = True,
                 work_folder : str = None,
                 melt_in_fluid : bool = False):
        """
        A python class to evaluate the solid water composition at a given pressure and temperature via a pre-computed pseudo-section at a fixed bulk composition (lithology).
        Parameters:
          * basename         - the base name of the lithology (required if csv_file not provided)
          * component_masses - a dictionary of the bulk composition component masses (required if csv_file not provided)
          * excluded_phases  - a list of the phases to exclude (required if csv_file not provided)
          * solution_models  - solution phases to use (required if csv_file not provided)
          * csv_file         - file name for a csv file to bypass Perple_X calculation (defaults to using a Perple_X calculation)
          * version          - Perple_X version to use (defaults to 7.1.9)
          * clean_tmp_folder - clean the temporary folder on destruction (default to True)
          * work_folder      - base working directory in which to perform calculation (defaults to default temporary directory)
          * melt_in_fluid    - include melt as a component of the general fluid (defaults to False)
        """
        self.basename = basename
        self.component_masses = component_masses
        self.excluded_phases = excluded_phases
        self.solution_models = solution_models
        self._df = None
        if csv_file is not None:
            self._df = pd.read_csv(csv_file, index_col=0)
            self._df.columns = self._df.columns.astype(float)
        else:
            if self.basename is None: raise RuntimeError("basename must be provided if csv_file is not")
            if self.component_masses is None: raise RuntimeError("component_masses must be provided if csv_file is not")
            if self.excluded_phases is None: raise RuntimeError("excluded_phases must be provided if csv_file is not")
            if self.solution_models is None: raise RuntimeError("solution_models must be provided if csv_file is not")
        if version not in ['7.1.9',]:
            raise RuntimeError("Unknown perple_x version.")
        self.version  = version
        self.clean_tmp_folder = clean_tmp_folder
        self.work_folder = work_folder
        self.melt_in_fluid = melt_in_fluid
        self.data_folder = pathlib.Path(os.path.join(basedir, os.pardir, "data", "perple_x_v"+self.version))
    
    def __del__(self):
        """Cleanup the working folder."""
        if self.clean_tmp_folder and hasattr(self, '_tmp_work_folder') and self._tmp_work_folder is not None:
            self._tmp_work_folder.cleanup()

    @property
    def initialized(self) -> bool:
        """Returns if the dataframe has been initialized."""
        return getattr(self, '_df', None) is not None

    @property
    def tmp_work_folder(self):
        """Return the temporary working directory as a pathlib.Path"""
        if not hasattr(self, '_tmp_work_folder') or self._tmp_work_folder is None:
            self._tmp_work_folder = tempfile.TemporaryDirectory(dir=self.work_folder)
        return pathlib.Path(self._tmp_work_folder.name)


# %% [markdown]
# If a CSV file has been provided then it is loaded directly into the dataframe, `df`, member of the class above.  Otherwise we need to perform a calculation of the pseudosection using Perple_X.  We do this using lazy instantiation for the `df` property of the class.  If uninitialized we call the Perple_X programs `build`, `vertex` and `werami` then load the resulting output and store the "H2O,wt%" as a pandas dataframe.

# %% tags=["active-ipynb-py"]
class PerpleXGrid(PerpleXGrid):
    @property
    def df(self):
        """Return the dataframe, intializing it if necessary through a Perple_X calculation"""
        if not self.initialized:
            # copy the perple_x input files
            shutil.copy( self.data_folder / 'perplex_option.dat', self.tmp_work_folder)
            shutil.copy( self.data_folder / 'solution_model.dat', self.tmp_work_folder)
            shutil.copy( self.data_folder / 'hp622ver.dat', self.tmp_work_folder)

            # set melt_is_fluid from the option provided
            option_file = self.tmp_work_folder / 'perplex_option.dat'
            value = 'T' if self.melt_in_fluid else 'F'
            lines = option_file.read_text().splitlines(keepends=True)
            for i, line in enumerate(lines):
                m = re.match(r'^(melt_is_fluid\s+)(\S+)(\s*)(\|.*)$', line)
                if m:
                    key, old_value, pad, rest = m.groups()
                    newline = '\n' if line.endswith('\n') else ''
                    lines[i] = key + value.ljust(len(old_value) + len(pad)) + rest + newline
                    break
            option_file.write_text(''.join(lines))

            # run perple_x build
            stdout = open(os.path.join(self.tmp_work_folder, 'build_'+self.basename + '.log'), 'w')
            stderr = open(os.path.join(self.tmp_work_folder, 'build_'+self.basename + '.err'), 'w')
            # basename
            # thermodynamic data file - hp622ver.dat
            # perplex option file - perplex_option.dat
            # transform default base components - n
            # computational mode - 2, constrained minimization on a 2d grid
            # calculation with a saturated fluid - n
            # calculation with saturated components - n
            # use chemical potentials, activities or fugacities as independent variables - n
            # select thermondynamic components (1 per line)
            # make P and T dependent - n
            # x-axis variable - 2, T
            # min and max T
            # min and max P
            # specify components by mass - y
            # component masses
            # output print file - y?
            # exclude pure and/or endmember phases - y
            # prompt for phases - n
            # excluded phases
            # include solution models - y
            # solution model file name - solution_model.dat
            # solution models (end with blank line)
            # calculation title
            input = self.basename+"""
            hp622ver.dat
            perplex_option.dat
            n
            2
            n
            n
            n
            """+os.linesep.join(k for k in self.component_masses.keys())+"""

            n
            2
            473 1673
            1000 80000
            y
            """+os.linesep.join(str(v) for v in self.component_masses.values())+"""
            y
            y
            n
            """+os.linesep.join(self.excluded_phases)+"""

            y
            solution_model.dat
            """+os.linesep.join(self.solution_models)+"""

            """+\
            self.basename
            input = os.linesep.join(line.lstrip() for line in input.splitlines())
            subprocess.run(["build-v"+self.version], input=input, text=True, stdout=stdout, stderr=stderr, cwd=self.tmp_work_folder)
            stdout.close()
            stderr.close()

            # run perple_x vertex
            stdout = open(os.path.join(self.tmp_work_folder, 'vertex_'+ self.basename + '.log'), 'w')
            stderr = open(os.path.join(self.tmp_work_folder, 'vertex_'+ self.basename + '.err'), 'w')
            input = self.basename
            subprocess.run(["vertex-v"+self.version], input=input, text=True, stdout=stdout, stderr=stderr, cwd=self.tmp_work_folder)
            stdout.close()
            stderr.close()

            # run perple_x werami
            stdout = open(os.path.join(self.tmp_work_folder, 'werami_'+ self.basename + '.log'), 'w')
            stderr = open(os.path.join(self.tmp_work_folder, 'werami_'+ self.basename + '.err'), 'w')
            # basename
            # 2D grid - 2
            # all phase and/or system properties (could try more compact output here) - 36
            # one system symmary per node (3 gives this plus all phases) - 1
            # include fluid in modal properties - n
            # change grid definition - y
            # min and max T
            # min and max P
            # num T, P nodes (designed for convenient/even 5C/0.02GPa grid)
            # end - 0
            input=self.basename+"""
            2
            36
            1
            n
            y
            473 1673
            1000 80000
            241 396
            0
            """
            subprocess.run(["werami-v"+self.version], input=input, text=True, stdout=stdout, stderr=stderr, cwd=self.tmp_work_folder)
            stdout.close()
            stderr.close()

            # load the data file
            datafile = os.path.join(self.tmp_work_folder, self.basename + '_1.tab')

            cols = ["T(K)", "P(bar)", "H2O,wt%"]

            # we need to find the row of the file that contains the header
            header_idx = None
            with open(datafile, 'r') as f:
                i = 0
                for line in f:
                    if all([c in line for c in cols]):
                        header_idx = i
                        break
                    i += 1

            # some sanity checks
            if header_idx is None:
                raise RuntimeError("Could not find header row")

            if header_idx < 1:
                raise RuntimeError("Unexpected number of header rows")

            long_df = pd.read_csv(datafile, sep=r"\s+", skiprows=header_idx-1, header=1, usecols=cols)
            # save the collapsed data frame
            self._df = long_df.pivot(index='P(bar)', columns='T(K)', values='H2O,wt%')

            # reset other stored variables
            self._interpolator = None
        return self._df


# %% [markdown]
# We include some convenience functions for accessing the pressure, temperature and water content from the dataframe.

# %% tags=["active-ipynb-py"]
class PerpleXGrid(PerpleXGrid):
    @property
    def P(self):
        """Return the pressure (in GPa)."""
        return self.df.index.to_numpy()/10000.0

    @property
    def T(self):
        """Return the temperature (in deg C)."""
        return self.df.columns.to_numpy() - 273.15

    @property
    def c_s_H2O(self):
        """Return the solid water content."""
        return self.df.to_numpy()


# %% [markdown]
# To quickly access the water content at any pressure and temperature (in the range of our calculation) we interpolate between the regular grid of points we just evaluated at.

# %% tags=["active-ipynb-py"]
class PerpleXGrid(PerpleXGrid):
    @property
    def interpolator(self):
        """Return the a pressure temperature interpolator."""
        if not hasattr(self, '_interpolator') or self._interpolator is None:
            self._interpolator = sp.interpolate.RegularGridInterpolator((self.P, self.T), self.c_s_H2O, method='linear')
        return self._interpolator

    def eval(self, P, T):
        """
        Evaluate the solid water content at a given pressure and temperature.
        Parameters:
          - P - pressure
          - T - temperature
        """
        Parr = np.clip(np.atleast_1d(P), a_min=self.P.min(), a_max=self.P.max())
        Tarr = np.clip(np.atleast_1d(T), a_min=self.T.min(), a_max=self.T.max())
        PT = np.stack((Parr, Tarr), axis=1)
        return {'c_s_H2O' : self.interpolator(PT)}

# %% [markdown]
# ## Demonstration
#
# We use several example lithologies provided by Geoff Abers (pers comm., 2025) as used in [Abers et al., Geosphere, 2020](https://doi.org/10.1130/GES02278.1) to provide our bulk compositions (and solution/excluded phases).  These are stored in the json file `abers_25.json`.

# %%
# with open(os.path.join(basedir, os.pardir, "data", "perple_x_v7.1.9", "abers_25", "abers_25.json"), "r") as file:
#     abers_25 = json.load(file)

# %% [markdown]
# And we can see the values of the oxides below.

# %%
# oxides = ['SiO2', 'TiO2', 'Al2O3', 'Cr2O3', 'FeO', 'MnO', 'MgO', 'CaO', 'Na2O', 'K2O', 'H2O', 'CO2']
# compositions = pd.DataFrame({lithology: values['component_masses'] for lithology, values in abers_25.items()}).T
# compositions = compositions[[oxide for oxide in oxides if oxide in compositions.columns]]
# compositions.index.name = 'lithology'
# compositions.style.format(precision=2, na_rep='-')

# %% [markdown]
# Running Perple_X on each of these compositions is slow so we have pre-computed the lookup tables and saved the output as CSV files.  To recalculate these, uncomment the code in the cell below.

# %%
# # for basename in abers_25.keys():
# #     grid = PerpleXGrid(basename=basename, 
# #                        component_masses=abers_25[basename]['component_masses'], 
# #                        excluded_phases=abers_25[basename]['excluded_phases'], 
# #                        solution_models=abers_25[basename]['solution_models'])
# #     filename = grid.data_folder/'abers_25'/ (basename+'_h2o.csv')
# #     print('saving '+basename+' to:', filename)
# #     grid.df.to_csv(filename)

# %% [markdown]
# ### Plot
#
# Having (previously) generated the thermodynamic data we can plot pressure-temperature pseudosections and compare them to geotherms along slabs.
#
# First we load some previous thermal models from [Wilson & van Keken, PEPS, 2023 (II)](http://dx.doi.org/10.1186/s40645-023-00588-6).

# %%
# zipfilename = pathlib.Path(os.path.join(basedir, os.path.pardir, os.path.pardir, "data", "vankeken_wilson_peps_2023_TF_lowres_minimal.zip"))
# if not zipfilename.is_file():
#     zipfileurl = 'https://zenodo.org/records/13234021/files/vankeken_wilson_peps_2023_TF_lowres_minimal.zip'
#     r = requests.get(zipfileurl, allow_redirects=True)
#     open(zipfilename, 'wb').write(r.content)
# assert hashlib.md5(open(zipfilename, 'rb').read()).hexdigest() == 'a8eca6220f9bee091e41a680d502fe0d'

# %% [markdown]
# We can then probe this data for select subduction zones (listed in `sznames` below).
#
# We create a slab object for each subduction zone, load its temperature data, and calculate the lithostatic pressure along several slab geotherms, storing the resulting data in the `szdata` dictionary.

# %%
# sznames = ['01_Alaska_Peninsula', '04_Cascadia']
#
# # set up a dictionary to hold the results
# szdata = {szname:{} for szname in sznames}
# resscale = 1.0 # resolution to probe along slab
#
# # ignoring sediments and using 2 km of serpentinized mantle
# layer_thicknesses = [0.0, 0.3, 0.3, 1.4, 5, 2]
# # offsets of the layer boundaries along the slab normal (negative is below the slab surface)
# layer_offsets = -np.cumsum(layer_thicknesses)
#
# rhow = 1000.0 # water density, kg/m^3
# rhom = 3300.0 # mantle density, kg/m^3
# g = 9.81 # gravity magnitude, m/s^2
#
# for szname in sznames:
#     szdict = allsz_params[szname]
#     slab = create_slab(szdict['xs'], szdict['ys'], resscale, szdict['lc_depth'])
#
#     # open up the correct file
#     tffilename = os.path.join('vankeken_wilson_peps_2023_TF_lowres_minimal', 'sz_suite_td', szdict['dirname']+'_minres_2.00_cfl_2.00.vtu')
#     tffilepath = os.path.join(basedir, os.path.pardir, os.path.pardir, 'data')
#     with zipfile.ZipFile(zipfilename, 'r') as z:
#         z.extract(tffilename, path=tffilepath)
#     tfgrid = pv.get_reader(os.path.join(tffilepath, tffilename)).read()
#
#     # slab bounding box
#     x0 = slab.x[0]
#     y0 = -15.0 # max sediment depth (because we're ignoring sediments)
#     xf = slab.x[-1]
#     yf = slab.y[-1]
#
#     # slab vertices (controlled by resscale above)
#     scoords = [(slab.interpcurves[0].points[0].x, slab.interpcurves[0].points[0].y, 0.0)]
#     scoords += [(curve.points[-1].x, curve.points[-1].y, 0.0) for curve in slab.interpcurves]
#     scoords = np.asarray(scoords).transpose()  # transpose now to avoid some issues later
#
#     # normals
#     snormals = np.stack([-slab.cs(scoords[0,:], nu=1), np.ones(scoords.shape[1]), np.zeros(scoords.shape[1])], axis=0)
#     snormags = np.sqrt(np.sum(snormals**2, axis=0))
#     snormals = snormals/snormags
#
#     # sz specific numbers
#     deltaxcoast = szdict['coast_distance']
#     lc_depth = szdict['lc_depth']
#     deltaztrench = -slab.y[0]
#     sztype = szdict['sztype']
#     rhoc = 2750.0 if sztype == 'continental' else 3.0e3
#
#     # lists to collate data
#     coordinates = []
#     Ts = []
#     Ps = []
#     for lt in layer_offsets:
#         nscoords = scoords + lt*snormals
#         # mask the coordinates so that they lie within the bounding box of the slab
#         nmask = (nscoords[0,:] >= x0) & (nscoords[0,:] <= xf) & (nscoords[1,:] <= y0) & (nscoords[1,:] >= yf)
#         nscoords = nscoords[:,nmask].transpose()
#
#         # topography/bathymetry above nscoords
#         zsurface = np.minimum(np.maximum(deltaztrench*(1.0 - nscoords[:,0]/max(deltaxcoast, np.finfo(float).eps)), 0.0), deltaztrench)
#         # adiabatic contribution (0.3 deg per km)
#         adiabat_T = -0.3*(nscoords[:,1]+zsurface)
#
#         # extract temperature
#         points = pv.PolyData(nscoords)
#         T = points.sample(tfgrid)['Temperature::PotentialTemperature']
#         # add adibat
#         T = T + adiabat_T
#
#         # depth of the slab above the dofs
#         zslab = np.asarray([-slab.intersectx(x)[1] for x in nscoords[:,0]])
#         P = (rhow*zsurface + 
#              # ^- contribution of water
#              rhoc*(np.minimum(lc_depth, zslab)-zsurface) + 
#              # ^- contribution of crust
#              rhom*(np.maximum(0.0, zslab-lc_depth)) + 
#              # ^- contribution of overriding mantle above slab
#              rhom*(-nscoords[:,1]-zslab))*g/1.e6 
#              # ^- contribution of subducting slab 
#              # (subtracts contribution if above slab 
#              #  so only valid if rhom is used in slab as well as mantle)
#
#         coordinates.append(nscoords)
#         Ts.append(T)
#         Ps.append(P)
#
#     # save the data
#     szdata[szname]['coords'] = coordinates
#     szdata[szname]['Ts'] = Ts
#     szdata[szname]['Ps'] = Ps
#     

# %% [markdown]
# We can now plot these slab geotherms on top of the pseudosections of slab water content.

# %%
# # dictionary of lithology basenames to plot along with their plot titles and the indices of their slab geotherms in szdata
# basenames = {'DMMdamp_25' : {'title': r'slab mantle ($c_b^\mathrm{H_2O}$ 2 wt%)',
#                              'inds': [4, 5]},
#              'gabbro_25'  : {'title': r'gabbro',
#                              'inds': [3, 4]}}
# data_folder = pathlib.Path(os.path.join(basedir, os.pardir, "data", "perple_x_v7.1.9", 'abers_25'))
#
# # shared contour levels
# vmin, vmax, dv = 0.0, 2.01, 0.01
# levels = np.arange(vmin, vmax+dv, dv)
#
# # colors for the subduction zone P-T ranges
# sz_colors = ['grey', 'black', 'magenta', 'white']
#
# fig, axs = pl.subplots(1, len(basenames), figsize=(4.5*len(basenames)+1.5, 4.5), 
#                        sharey=True, squeeze=False, layout='constrained')
# axs = axs[0]
# for ax, basename in zip(axs, basenames.keys()):
#     grid = PerpleXGrid(csv_file=data_folder/(basename+'_h2o.csv'))
#     c = ax.contourf(grid.T, grid.P, grid.c_s_H2O, levels=levels, cmap="jet_r")
#     title = basenames[basename].get('title', basename)
#     ax.set_title(title)
#     if 'inds' in basenames[basename]:
#         assert len(basenames[basename]['inds']) == 2
#         # overlay the range of slab P-T paths (between the two inds) for each subduction zone
#         i0, i1 = basenames[basename]['inds']
#         for s, szname in enumerate(szdata.keys()):
#             num, label = szname.split('_', 1)
#             label = f"{int(num)} {label.replace('_', ' ')}"
#             color = sz_colors[s % len(sz_colors)]
#             T0, P0 = szdata[szname]['Ts'][i0], szdata[szname]['Ps'][i0]
#             T1, P1 = szdata[szname]['Ts'][i1], szdata[szname]['Ps'][i1]
#             # the paths have different numbers of points so interpolate both onto a common pressure range
#             Pcommon = np.linspace(max(P0.min(), P1.min()), min(P0.max(), P1.max()), 200)
#             T0common = np.interp(Pcommon, P0[np.argsort(P0)], T0[np.argsort(P0)])
#             T1common = np.interp(Pcommon, P1[np.argsort(P1)], T1[np.argsort(P1)])
#             ax.fill_betweenx(Pcommon, T0common, T1common, color=color, alpha=0.4, label=label)
#             ax.plot(T0, P0, color=color, linewidth=1)
#             ax.plot(T1, P1, color=color, linewidth=1)
#     ax.set_xlim(grid.T.min(), grid.T.max())
#     ax.set_ylim(0.5, 7.5)
#     ax.legend(loc='lower right', fontsize='small')
#     ax.set_xlabel(r"T ($^\circ$C)")
#     ax.set_box_aspect(1)
# axs[0].set_ylabel(r"P (GPa)")
# cbar = fig.colorbar(c, ax=axs, label=r"$c_s^{\mathrm{H_2O}}$ (wt%)")
# cbar.set_ticks(np.arange(vmin, vmax, 1, dtype=np.int32))
# fig.savefig(output_folder / 'example_pseudosections.png', dpi=400)

# %% [markdown]
# This is a visual representation of how different slabs travel different P-T paths and cross different parts of the pseudosection.  In the [next notebook](./5.2c_slab_release_lookup.ipynb) we will design a class to represent the slab and quantify its fluid release using the same thermodynamic models as demonstrated here.

# %% [markdown]
#
