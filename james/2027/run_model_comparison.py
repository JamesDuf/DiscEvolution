import os
import json
import sys
# Add the path to the DiscEvolution directory
#sys.path.append(os.path.abspath(os.path.join('..')) + '/')
#sys.path.append('Insert/Path/to/DiscEvolution')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from cycler import cycler
import h5py

from DiscEvolution.constants import *
from DiscEvolution.grid import Grid
from DiscEvolution.star import SimpleStar
from DiscEvolution.eos import IrradiatedEOS, LocallyIsothermalEOS, SimpleDiscEOS, DeadZoneEOS
from DiscEvolution.disc import *
from DiscEvolution.viscous_evolution import ViscousEvolution, ViscousEvolutionFV, LBP_Solution, HybridWindModel, TaboneSolution
from DiscEvolution.disc import AccretionDisc
from DiscEvolution.dust import *
from DiscEvolution.dust import PlanetesimalFormation
from DiscEvolution.planet_formation import *
from DiscEvolution.diffusion import TracerDiffusion
from DiscEvolution.opacity import Tazzari2016, Zhu2012
from DiscEvolution.chemistry import *
from copy import deepcopy

import time
start_time = time.time()
plt.rcParams.update({'font.size': 16})

from DiscEvolution.solvers import *


gas_solver=ViscousEvolutionFV

def compute_ice_lines(chem, grid, threshold=0.5):
    """
    Compute ice line radius for each molecular species.

    Parameters:
    -----------
    chem : MolecularIceAbund
        Chemistry object with gas and ice abundances for each species
    grid : Grid
        Grid object with Rc radial positions (in AU)
    threshold : float
        Condensation fraction threshold (0-1) to define ice line. Default=0.5

    Returns:
    --------
    ice_lines : ndarray of shape (Nspec,)
        Ice line radius (AU) for each species. NaN if no clear transition.
    """
    Nspec = chem.ice.Nspec
    ice_lines = np.full(Nspec, np.nan)

    for i, species in enumerate(chem.ice.names):
        # Get gas and ice abundances for this species
        ice_abund = chem.ice.data[i, :]
        gas_abund = chem.gas.data[i, :]

        # Compute ice fraction
        total_abund = ice_abund + gas_abund

        # Skip if total abundance is essentially zero everywhere
        if np.max(total_abund) < 1e-300:
            continue

        ice_fraction = np.divide(ice_abund, total_abund,
                                 where=total_abund > 0,
                                 out=np.zeros_like(ice_abund))

        # Check if there's a meaningful transition (not always 0 or 1)
        min_frac = np.min(ice_fraction[total_abund > 0]) if np.any(total_abund > 0) else 0
        max_frac = np.max(ice_fraction[total_abund > 0]) if np.any(total_abund > 0) else 0

        # Skip if no transition (all gas or all ice)
        if (max_frac - min_frac) < 0.1:
            continue

        # Find where ice_fraction crosses threshold
        # Look for sign change in (ice_fraction - threshold)
        crossing = np.diff(np.sign(ice_fraction - threshold))

        # Find indices where crossing occurs
        cross_idx = np.where(crossing != 0)[0]

        if len(cross_idx) > 0:
            # Use the first crossing (innermost ice line)
            idx = cross_idx[0]

            # Linear interpolation to find exact crossing point
            f1, f2 = ice_fraction[idx], ice_fraction[idx + 1]
            r1, r2 = grid.Rc[idx], grid.Rc[idx + 1]

            # Interpolate radius where ice_fraction = threshold
            if abs(f2 - f1) > 1e-10:
                ice_lines[i] = r1 + (threshold - f1) / (f2 - f1) * (r2 - r1)
            else:
                ice_lines[i] = r1

    return ice_lines

def run_model(config, cli_output_dir=None):
    """
    Run the disk evolution model and plot the results.
    
    Parameters:
    config (dict): Configuration dictionary containing all parameters.
    cli_output_dir (str, optional): Output directory from command-line argument (highest priority).
    """
    # Extract parameters from config
    grid_params = config['grid']
    sim_params = config['simulation']
    star_params = config['star']
    disc_params = config['disc']
    eos_params = config['eos']
    transport_params = config['transport']
    dust_growth_params = config['dust_growth']
    planet_params = config['planets']
    chemistry_params = config["chemistry"]
    planetesimal_params = config['planetesimal']
    wind_params = config["winds"]

    # torque maps saving
    torque_params = config.get('torque_maps', {})   # defaults to non-saving so that config files without this key won't break
    save_torque_maps = torque_params.get('save', False)
    if save_torque_maps:
        n_mass = torque_params.get('n_mass', 100)
        mass_array = np.logspace(
            torque_params.get('log_Mmin', -2),
            torque_params.get('log_Mmax', 3),
            n_mass
        )
    save_torque_movie = torque_params.get('movie', False)
    
    # Set up disc
    # ========================

    # Create the grid
    grid = Grid(grid_params['rmin'], grid_params['rmax'], grid_params['nr'], spacing=grid_params['spacing'])
    
    # Create the star
    star = SimpleStar(M=star_params["M"], R=star_params["R"], T_eff=star_params['T_eff'])

    # Create time array
    if sim_params['t_interval'] == "power":
        # Determine the number of points needed
        if sim_params['t_initial'] == 0:
            num_points = int(np.log10(sim_params['t_final'])) + 1
            times = np.logspace(0, np.log10(sim_params['t_final']), num=num_points) * 2 * np.pi
        else:
            num_points = int(np.log10(sim_params['t_final'] / sim_params['t_initial'])) + 1
            times = np.logspace(np.log10(sim_params['t_initial']), np.log10(sim_params['t_final']), num=num_points) * 2 * np.pi
    elif type(sim_params['t_interval']) == list:
        times = np.array(sim_params['t_interval']) * 2 * np.pi * 1e6
    else:
        times = np.arange(sim_params['t_initial'], sim_params['t_final'], sim_params['t_interval']) * 2 * np.pi
    # define opacity class used. If not Tazzari, defaults to Zhu in IrradiatedEOS.
    if eos_params["opacity"] == "Tazzari":
        #kappa = Tazzari2016
        kappa = Tazzari2016()
    elif eos_params["opacity"] == "Zhu2012":
        kappa = Zhu2012
    else:
        kappa = Zhu2012

    # removed other solver types for simplicity 

    if grid_params['type'] == 'winds-alpha':
        # For fixed Rd, Mdot and Mdisk, solve for alpha with disk winds

        # extract params
        Mdot=disc_params['Mdot'] # solar masses per year
        Mdisk=disc_params['M']* Msun
        Rd=disc_params['Rd']
        e_rad=wind_params["e_rad"]
        Sc = disc_params["Sc"]
        gamma = disc_params['gamma']
        R = grid.Rc

        # For comparion, switching between psi solver and computing mdot from alphas
        solve_psi = wind_params.get("solve_psi", True)          # Default to True to ensure configs without this field work  
        alpha_DW_input = wind_params.get("alpha_DW", None)

        # Bootstrap-only guess: used solely to converge the initial Sigma
        # profile via a scalar IrradiatedEOS surrogate. This value is fully
        # discarded once the real DeadZoneEOS/psi solve runs afterwards
        alpha_boot = eos_params["alpha_SS_dead"]        # Bootstrap should start from the known dead-zone alpha
        psi_boot = 1.0
        lambda_DW_boot = 1/(2*(1 - e_rad)*(3/psi_boot + 1)) + 1

        # initial guess for Sigma
        Sigma_d = Mdisk/(2 * np.pi * (Rd*AU)**2)
        xi = 0
        Sigma = Sigma_d * (R/Rd)**(xi - gamma) * np.exp(-(R/Rd)**(2 - gamma))

        # define an initial disc and gas class to be used later
        disc = AccretionDisc(grid, star, eos=None, Sigma=Sigma)
        gas_temp = HybridWindModel(psi_boot, lambda_DW_boot)

        # scale Sigma by current Mtot just in case Sigma is not quite at the correct value to have the desired Mdisk (which often happens)
        Mtot = disc.Mtot()
        Sigma[:] *= Mdisk / Mtot

        for i in range(100):
            # Create the EOS
            if eos_params["type"] == "SimpleDiscEOS":
                eos = SimpleDiscEOS(star, alpha_t=alpha_boot)
            elif eos_params["type"] == "LocallyIsothermalEOS":
                eos = LocallyIsothermalEOS(star, eos_params['h0'], eos_params['q'], alpha_boot)
            elif eos_params["type"] in ("IrradiatedEOS"):
                eos = IrradiatedEOS(star, alpha_t=alpha_boot, kappa=kappa, psi=psi_boot, e_rad=e_rad, Tmax=eos_params["Tmax"])
            else: 
                break

            # update eos with grid and Sigma
            eos.set_grid(grid)
            eos.update(0, Sigma)

            # define new disc 
            disc = AccretionDisc(grid,star,eos,Sigma)

            # find current Mdot in the disc given Sigma and current eos
            vr = gas_temp.viscous_velocity(disc,Sigma)
            Mdot_actual = disc.Mdot(vr)[0] # solar masses per year

            # Scale alpha_boot directly by target/actual Mdot
            alpha_boot_new = alpha_boot*Mdot/Mdot_actual
            alpha_boot = 0.5 * (alpha_boot + alpha_boot_new) # average done to damp oscillations in numerical solution

            if grid_params["smart_binning"]:
                # if using smart binning, re-create the grid and Sigma profile
                cutoff = np.where(Sigma < 1e-7)[0]
                
                if cutoff.shape == (0,):
                    continue

                grid_params['rmax'] = grid.Rc[cutoff[0]]
                grid_params['nr'] = cutoff[0]
                grid = Grid(grid_params['rmin'], grid_params['rmax'], grid_params['nr'], spacing=grid_params['spacing'])
                Sigma = np.split(Sigma, [cutoff[0]])[0]

        if eos_params["type"] == "DeadZoneEOS":
            alpha_SS_dead = eos_params["alpha_SS_dead"]
            alpha_SS_active = eos_params["alpha_SS_active"]

            eos = DeadZoneEOS(
                star,
                psi=psi_boot, 
                Mdot=Mdot,
                alpha_guess=alpha_SS_dead,          # use the alpha_SS dead given as free parameter not the old alpha_SS that was being passed in the JSON 
                evolution_model=eos_params["evolution_model"],
                ionization_model=eos_params["ionization_model"],         #TODO: document this addition
                r0=eos_params.get("r0"), 
                r1=eos_params.get("r1"),
                r_floor=eos_params.get("r_floor"),
                t0=eos_params.get("t0"), 
                t1=eos_params.get("t1"),
                t_initial_yr=sim_params["t_initial"],
                kappa=kappa, 
                e_rad=e_rad, 
                Tmax=eos_params["Tmax"],
                warm_start=eos_params.get("warm_start", True),
            )
            eos.set_grid(grid)
            eos.update(0, Sigma)

            # Rebuild disc so it actually points at the new DeadZoneEOS
            # (alpha_SS_dead), not the stale surrogate IrradiatedEOS.
            disc = AccretionDisc(grid, star, eos, Sigma)

            # Fresh wind model for the solver — psi here is just an initial
            # guess; the solver should be varying it, not gas_temp's psi
            # left over from the bootstrap.
            gas_dead = HybridWindModel(psi_boot, lambda_DW_boot)

            # solve the interior (dead-zone) psi for target Mdot, holding
            # alpha_SS_dead fixed at its config value
            psi_dead = psi_from_alpha_SS_Mdot_RootFinder(
                eos, 
                disc, 
                gas_dead, 
                Mdot,
            )    
            
            # Constant alpha_DW throughout the disc derived from the solved
            # dead-zone psi and the (fixed) dead-zone alpha_SS.
            alpha_DW = psi_dead * alpha_SS_dead
            
            # Since alpha_DW is constant, psi varies where alpha_SS varies
            psi_active = alpha_DW / alpha_SS_active

            eos = DeadZoneEOS(
                star,
                psi=psi_dead, 
                Mdot=Mdot,
                alpha_guess=alpha_SS_dead,          # use the alpha_SS dead given as free parameter not the old alpha_SS that was being passed in the JSON 
                evolution_model=eos_params["evolution_model"],
                ionization_model=eos_params["ionization_model"],         #TODO: document this addition
                r0=eos_params.get("r0"), 
                r1=eos_params.get("r1"),
                r_floor=eos_params.get("r_floor"),
                t0=eos_params.get("t0"), 
                t1=eos_params.get("t1"),
                t_initial_yr=sim_params["t_initial"],
                kappa=kappa, 
                e_rad=e_rad, 
                Tmax=eos_params["Tmax"],
                warm_start=eos_params.get("warm_start", True),
            )
            eos.set_grid(grid)
            eos.update(0, Sigma)

            eos.build_alpha_psi_arrays(
                alpha_dead=alpha_SS_dead,
                alpha_active=alpha_SS_active,
                psi_dead=psi_dead,
                psi_active=psi_active,
                w=eos_params.get("w", 1.0),
            )

            # Recompute the final thermodynamic and ionisation state
            eos.update(0, Sigma)
            disc = AccretionDisc(grid, star, eos, Sigma)

            # Recompute the wind lever arm consistently with the solved dead-zone psi.
            psi_profile = np.asarray(eos._psi, dtype=float)     
            psi_safe = np.clip(psi_profile, 1e-8, None)         # safe for division by zero
            lambda_DW = 1.0 / ( 2.0*(1.0 - e_rad)*(3.0/psi_safe + 1.0) ) + 1.0

        if eos_params["type"] == "IrradiatedEOS":
            alpha_dead = eos_params["alpha_SS_dead"]

            eos = IrradiatedEOS(
                star,
                alpha_t=alpha_dead, 
                kappa=kappa, 
                psi=psi_boot, 
                e_rad=e_rad, 
                Tmax=eos_params["Tmax"],
            )
            eos.set_grid(grid)
            eos.update(0, Sigma)

            # Rebuild disc so it actually points at the new DeadZoneEOS
            # (alpha_SS_dead), not the stale surrogate IrradiatedEOS.
            disc = AccretionDisc(grid, star, eos, Sigma)

            # Fresh wind model for the solver — psi here is just an initial
            # guess; the solver should be varying it, not gas_temp's psi
            # left over from the bootstrap.
            gas_dead = HybridWindModel(psi_boot, lambda_DW_boot)

            psi_dead = psi_from_alpha_SS_Mdot_RootFinder(
                eos, 
                disc, 
                gas_dead, 
                Mdot,
                # psi_space = np.logspace(-4, 2, num=1000),
                # verbose=True
            )
            # print(psi_dead)

            # Rebuild the EOS using exactly the dead-zone inner-region values
            eos = IrradiatedEOS(
                star,
                alpha_t=alpha_dead,
                kappa=kappa,
                psi=psi_dead,
                e_rad=e_rad,
                Tmax=eos_params["Tmax"],
            )
            eos.set_grid(grid)
            eos.update(0, Sigma)

            disc = AccretionDisc(grid, star, eos, Sigma)

            psi_profile = np.full_like(grid.Rc, psi_dead, dtype=float)
            lambda_DW = 1.0 + 1.0 / (
                2.0 * (1.0 - e_rad) * (3.0 / psi_profile + 1.0)
            )
                        
            # Not used but needed for HDF5 saving not to crash
            alpha_SS_dead = eos_params["alpha_SS_dead"]
            alpha_SS_active = alpha_SS_dead
            psi_active = psi_dead
            alpha_DW = psi_dead * alpha_SS_dead

    # Removed other solvers for simplicity 

    # Set up dynamics
    # ========================
    gas = None
    if transport_params['gas_transport']:
        if wind_params["on"]:
            gas = HybridWindModel(
                psi_profile, 
                lambda_DW,
            )
        else:
            gas = gas_solver()
    
    diffuse = None
    if transport_params['diffusion']:
        diffuse = TracerDiffusion(Sc=disc_params["Sc"])

    dust = None
    if transport_params['radial_drift']:
        dust = SingleFluidDrift(diffusion=diffuse, settling=dust_growth_params['settling'], van_leer=transport_params['van_leer'])
        diffuse = None

    # Set disc model
    # ========================
    try:
        disc = DustGrowthTwoPop(grid, star, eos, disc_params['d2g'], 
            Sigma=Sigma, feedback=dust_growth_params["feedback"], Sc=disc_params["Sc"],
            f_ice=dust_growth_params['f_ice'], thresh=dust_growth_params['thresh'],
            uf_0=dust_growth_params["uf_0"], uf_ice=dust_growth_params["uf_ice"], gas=gas
        )
    except Exception as e:
        #disc = DustGrowthTwoPop(grid, star, eos, disc_params['d2g'], Sigma=Sigma, f_ice=dust_growth_params['f_ice'], thresh=dust_growth_params['thresh'])
        raise e

    # Torque map helper (needs disc to exist)
    if save_torque_maps:
        def compute_torque_map(disc):
            """Return (Gamma_L, Gamma_C, Gamma_total) maps, shape (n_mass, nR)."""
            TypeI = TypeIMigration(disc)
            radius_array = disc.R
            GL = np.zeros((len(mass_array), len(radius_array)))         # Lindblad
            GC = np.zeros_like(GL)                                      # Corotation
            GT = np.zeros_like(GL)                                      # Total
            GN = np.zeros_like(GL)                                      # normalization factors
            for i, Mp in enumerate(mass_array):
                Mp_arr = np.ones_like(radius_array) * Mp
                GL[i], GC[i], GT[i], GN[i] = TypeI.compute_torques_HDF5(radius_array, Mp_arr)
            return GL, GC, GT, GN
    
    
    # Set up Chemistry
    # =======================
    disc.chem = None
    if chemistry_params["on"]:

        # extract params
        N_cell = grid_params["nr"]

        # choose chemical model
        if chemistry_params["chem_model"] == "Simple":
            chemistry = SimpleCOChemOberg()
        elif chemistry_params["chem_model"] == "Equilibrium":
            chemistry = EquilibriumCOChemOberg(a=1e-5)
        elif chemistry_params["chem_model"] == "Equilibrium_Fixed":
            chemistry = EquilibriumCOChemOberg(a=1e-5,fix_ratios=True)
        elif chemistry_params["chem_model"] == "TimeDep":
            chemistry = TimeDepCOChemOberg(a=1e-5)
        else:
            raise Exception("Valid chemistry model not selected. Choose Simple, Equilibrium, or TimeDep")
        
        # Setup the dust-to-gas ratio from the chemistry
        X_solar = SimpleCOAtomAbund(N_cell) # data array containing abundances of atoms
        X_solar.set_solar_abundances() # redefines abundances by multiplying with specific constants

        # Iterate ice fractions to get the dust-to-gas ratio:
        for i in range(100):
            if chemistry_params["assert_d2g"]:

                # find the total gas and dust mass.
                M_dust = np.trapezoid(disc.Sigma_D.sum(0), np.pi*grid.Rc**2)
                M_gas = np.trapezoid(disc.Sigma_G, np.pi*grid.Rc**2)

                # calculate a modification fraction by dividing the wanted dust fraction by the current dust fraction.
                mod_frac = disc_params["d2g"]/(M_dust/M_gas)

                # multiply modification fraction into dust fraction to assert wanted dust fraction.
                disc.dust_frac[:] = disc.dust_frac*mod_frac

            dust_frac = disc.dust_frac.sum(0)
            
            # Returns MolecularIceAbund class containing SimpleCOMolAbund for gas and ice
            chem = chemistry.equilibrium_chem(disc.T, 
                                            disc.midplane_gas_density,
                                            dust_frac,
                                            X_solar)
            disc.initialize_dust_density(chem.ice.total_abund)
        disc.chem = chem

        disc.update_ices(disc.chem.ice)
        Natom=disc.chem.ice.atomic_abundance().data.shape[0] 
        Nmol=disc.chem.gas.data.shape[0]
    else:
        # Set dummy dimensions when chemistry is off
        Natom = 1
        Nmol = 1

    
    # Set up planetesimals
    # ========================
    disc._planetesimal = None
    if planetesimal_params['active']:
        disc._planetesimal = PlanetesimalFormation(
            disc, 
            d_planetesimal=planetesimal_params['diameter'], 
            St_min=planetesimal_params['St_min'], 
            St_max=planetesimal_params['St_max'], 
            pla_eff=planetesimal_params['pla_eff']
        )

    # Set up planet(s)
    # ========================
    if planet_params['include_planets']:
        
        if chemistry_params["on"]:
            Nchem=disc.chem.ice.data.shape[0]
            planets = Planets(Nchem=Nchem)
        else:
            planets = Planets(Nchem=0)
        
        planet_model = Bitsch2015Model(
            disc, pb_gas_f=planet_params["pb_gas_f"], 
            migrate=planet_params["migrate"], 
            pebble_acc=planet_params["pebble_accretion"],
            gas_acc=planet_params["gas_accretion"],
            # planetesimal_acc=planet_params["planetesimal_accretion"],                         # NEW MIG AND INSITU PARAMS ON BY DEFAULT
            winds = wind_params["on"]
        )
        planet_model.set_disc(disc)

        Mp = planet_params['Mp']
        Rp = planet_params['Rp']
        for i in range(len(Mp)):
            if chemistry_params["on"]:
                # we assume planets start with no envelope
                X_core = []

                for d, ice_spec in enumerate(disc.chem.ice.data):
                    X_core.append(disc.interp(Rp[i], ice_spec)/disc.interp(Rp[i], disc.dust_frac[:2].sum(0)))

                X_core = np.array(X_core)
                X_env = np.zeros(X_core.shape)

                planets.add_planet(planet_params["implant_time"][i], Rp[i], Mp[i], 0, X_core, X_env)
            else:
                planets.add_planet(planet_params["implant_time"][i], Rp[i], Mp[i], 0)

        time_keeper = []
        Rs, Mcs, Mes, Mdot_tracker, X_cores, X_envs, disk_Mdot_star, disk_Mdot_p, disk_Mass, Tc, Sigc = [], [], [], [], [], [], [], [], [], [], []
        

        for i, planet in enumerate(planets):
            Rs.append([])
            Mcs.append([])
            Mes.append([])
            Mdot_tracker.append([])
            disk_Mdot_p.append([])

            if chemistry_params["on"]:
                X_cores.append([[] for num in range(0, Nchem, 1)]) 
                X_envs.append([[] for num in range(0, Nchem, 1)])
        
        # first data point

        disk_v=disc._gas.viscous_velocity(disc, disc.Sigma)
        disk_Mdot=-2*np.pi * disc._grid.Rc[0:-1] * disc.Sigma[0:-1] * disk_v * (AU*AU)*(yr/Msun)
        disk_Mdot_star.append(disk_Mdot[0])
        disk_Mass.append(disc.Mtot())
        Tc.append(disc.T[0])
        Sigc.append(disc.Sigma[0])
        for count, planet in enumerate(planets):
            Rs[count].append(planet.R.copy())
            Mcs[count].append(planet.M_core.copy())
            Mes[count].append(planet.M_env.copy())
            #Mdot_tracker[count].append(planet_model._peb_acc.computeMdot(planet.R, planet.M))
            disk_Mdot_p[count].append(np.interp(planet.R,grid.Rc[0:-1],disk_Mdot))
            if chemistry_params["on"]:
                for count2, chem in enumerate(planet.X_core):
                    X_cores[count][count2].append(chem)
                    X_envs[count][count2].append(planet.X_env[count2])

        time_keeper.append(0)

    
    # find Mdot to display below
    vr = disc._gas.viscous_velocity(disc, Sigma)
    Mdot = disc.Mdot(vr[0])
        
    # this is to synchronize colors
    d = 0 
    nplanets = len(config["planets"]["Mp"])



    # ========================
    # Run model (HDF5 streaming)
    # ========================
    t = 0
    n = 0
    if (alpha_SS_dead > 0.1) or (alpha_SS_dead<1.e-5):          
        print("Not Running model - alpha_SS_dead out of range.  Alpha, Rd, Mdisk=",  alpha_SS_dead, Rd, disc.Mtot()/Msun)
    else:
        print("Running model.  Alpha_SS_dead, Rd, Mdisk=", alpha_SS_dead, Rd, disc.Mtot()/Msun)

        # Output filename (HDF5)
        # Priority: CLI argument > environment variable > config file > default
        output_dir = cli_output_dir or os.environ.get('DISCEVOLUTION_OUTPUT', sim_params.get('output_dir', './output'))
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"winds_mig_psi{psi_dead:.3e}_Mdot{disc_params['Mdot']:.1e}_M{disc_params['M']:.1e}_Rd{disc_params['Rd']:.1e}_{timestamp}.h5"
        outfile = os.path.join(output_dir, filename)

        with h5py.File(outfile, "w") as h5f:

            # Scalars
            h5f.create_dataset("t", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("disk_Mdot_star", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("disk_Mass", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("Tc", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("Sigc", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("R_dz_t", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.attrs["alpha_SS_dead"] = float(alpha_SS_dead)
            h5f.attrs["alpha_SS_active"] = float(alpha_SS_active)
            h5f.attrs["psi_dead"] = float(psi_dead)
            h5f.attrs["psi_active"] = float(psi_active)
            h5f.attrs["alpha_DW"] = float(alpha_DW)

            # Per-planet extendable datasets

            if planet_params['include_planets']:
                grp_Mcs   = h5f.create_group("Mcs")
                grp_Mes   = h5f.create_group("Mes")
                grp_Rp    = h5f.create_group("Rp")
                grp_Mdotp = h5f.create_group("disk_Mdot_p")
                grp_Xc    = h5f.create_group("X_cores")
                grp_Xe    = h5f.create_group("X_envs")
                grp_ice_lines = h5f.create_group("ice_lines")
                grp_M_transition = h5f.create_group("M_transition")
                grp_M_iso = h5f.create_group("M_iso")
                nchem_core = len(planets[0].X_core)
                nchem_env  = len(planets[0].X_env)
                for ip in range(nplanets):
                    grp_Mcs.create_dataset(str(ip), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
                    grp_Mes.create_dataset(str(ip), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
                    grp_Rp.create_dataset(str(ip), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
                    grp_Mdotp.create_dataset(str(ip), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
                    grp_ice_lines.create_dataset(str(ip), shape=(0, Nmol), maxshape=(None, Nmol), dtype="f8", chunks=(1024, Nmol))
                    grp_M_transition.create_dataset(str(ip), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
                    grp_M_iso.create_dataset(str(ip), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))

                    pgrp_c = grp_Xc.create_group(str(ip))
                    pgrp_e = grp_Xe.create_group(str(ip))
                    for js in range(nchem_core):
                        pgrp_c.create_dataset(str(js), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
                    for js in range(nchem_env):
                        pgrp_e.create_dataset(str(js), shape=(0,), maxshape=(None,), dtype="f8", chunks=(1024,))
            # Save the grid once
            if "R" not in h5f:
                h5f.create_dataset("R", data=grid.Rc)

            # Disk profiles (snapshots)
            nR = len(grid.Rc)
            h5f.create_dataset("time_snap", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("Sigma_G", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("Sigma_dust", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("Sigma_pebbles", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("Vdrift", shape=(0, 2, nR), maxshape=(None, 2, nR), dtype="f8")
            h5f.create_dataset("Sigma_pebble_size", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("disk_atom_gas_abund", shape=(0, Natom, nR), maxshape=(None, Natom, nR), dtype="f8")
            h5f.create_dataset("disk_mol_gas_abund", shape=(0, Nmol, nR), maxshape=(None, Nmol, nR), dtype="f8")
            h5f.create_dataset("disk_atom_ice_abund", shape=(0, Natom, nR), maxshape=(None, Natom, nR), dtype="f8")
            h5f.create_dataset("disk_mol_ice_abund", shape=(0, Nmol, nR), maxshape=(None, Nmol, nR), dtype="f8")
            h5f.create_dataset("disk_ice_lines", shape=(0, Nmol), maxshape=(None, Nmol), dtype="f8")
            if config["planetesimal"]["active"]:
                h5f.create_dataset("Sigma_planetesimals", shape=(0, nR), maxshape=(None, nR), dtype="f8")
                h5f.create_dataset("disk_planetesimal_atom_abund", shape=(0, Natom, nR), maxshape=(None, Natom, nR), dtype="f8")
                h5f.create_dataset("disk_planetesimal_mol_abund", shape=(0, Nmol, nR), maxshape=(None, Nmol, nR), dtype="f8")
            h5f.create_dataset("T", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("xe", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("zeta", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("zeta_CR", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("zeta_XR", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("eta_diff", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("Lambda", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("n_density", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("NH", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("tau_XR", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("JXR", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("sigmaXR", shape=(0,), maxshape=(None,), dtype="f8")
            h5f.create_dataset("B_xe", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("C_xe", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("D_xe", shape=(0, nR), maxshape=(None, nR), dtype="f8")

            # Dead-zone / disc-structure diagnostics
            h5f.create_dataset("alpha_R", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("psi_R", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("P", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("rho_mid", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("nu", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("H", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            nSt = np.asarray(disc.Stokes()).shape[0]
            h5f.create_dataset("St", shape=(0, nSt, nR), maxshape=(None, nSt, nR), dtype="f8")
            h5f.create_dataset("Sigma_grain_size", shape=(0, nR), maxshape=(None, nR), dtype="f8")
            h5f.create_dataset("R_dz", shape=(0,), maxshape=(None,), dtype="f8")
            
            # v_r and Mdot_r
            nR_faces = nR - 1  # Add this line
            h5f.create_dataset("v_r", shape=(0, nR_faces), maxshape=(None, nR_faces), dtype="f8")
            h5f.create_dataset("Mdot_r", shape=(0, nR_faces), maxshape=(None, nR_faces), dtype="f8")
            h5f.create_dataset("R_faces", data=(grid.Rc[:-1] + grid.Rc[1:]) / 2.0)

            # Torque maps
            if save_torque_maps:
                nM = len(mass_array)
                h5f.create_dataset("torque_mass_array", data=mass_array)
                h5f.create_dataset("Gamma_L", shape=(0, nM, nR), maxshape=(None, nM, nR), dtype="f8")
                h5f.create_dataset("Gamma_C", shape=(0, nM, nR), maxshape=(None, nM, nR), dtype="f8")
                h5f.create_dataset("Gamma_T", shape=(0, nM, nR), maxshape=(None, nM, nR), dtype="f8")
                h5f.create_dataset("Gamma_N", shape=(0, nM, nR), maxshape=(None, nM, nR), dtype="f8")
            
            if save_torque_movie:
                h5f.create_dataset("time_movie", shape=(0,), maxshape=(None,), dtype="f8")


            # 3 planet case study diagnostics 
            diag = h5f.create_group("growth_diagnostics")
            diag.create_dataset("planet_index", data=np.arange(planets.N))
            diag.create_dataset("initial_Rp", data=planets.R)
            diag.attrs["sampling"] = "After planet integration, before disc.update"
            diag.attrs["rate_units"] = "Earth masses/year"
            diag.attrs["Sigma_peb_units"] = "g/cm^2"
            diag.attrs["length_units"] = "AU"
            diag.attrs["delta_v_units"] = "AU/code time"
            diag.attrs["tf_tB_units"] = "code time; 1 year = 2*pi code time"
            diag.attrs["rho_peb_units"] = "Earth masses/AU^3"
            # puberty growth diagnostics 
            for name in ["a_frag_t", "a_drift", "a_frag_d"]:
                    d = h5f.create_dataset(
                        name, shape=(0, nR), maxshape=(None, nR), dtype="f8"
                    )
                    d.attrs["units"] = "cm"

            # ==================================================
            # Initial write at t = 0 (if not already included in tinterval)
            # ==================================================
            disk_v = disc._gas.viscous_velocity(disc, disc.Sigma)
            disk_Mdot = -2*np.pi * disc._grid.Rc[0:-1] * disc.Sigma[0:-1] * disk_v * (AU*AU)*(yr/Msun)
            if 0.0 not in sim_params['t_interval']:
                # Scalars
                for name in ["t", "disk_Mdot_star", "disk_Mass", "Tc", "Sigc", "R_dz_t"]:
                    h5f[name].resize(1, axis=0)
                h5f["t"][0]              = 0.0
                h5f["disk_Mdot_star"][0] = disk_Mdot[0]
                h5f["disk_Mass"][0]      = disc.Mtot()
                h5f["Tc"][0]             = disc.T[0]
                h5f["Sigc"][0]           = disc.Sigma[0]
                _R_dz_val = getattr(disc._eos, "_R_dz", np.nan)
                h5f["R_dz_t"][0]         = float(_R_dz_val) if _R_dz_val is not None else np.nan

                # Per-planet

                if planet_params['include_planets']:
                    for ip, planet in enumerate(planets):
                        for name, val, grp in [
                            ("Mcs", planet.M_core.copy(), grp_Mcs),
                            ("Mes", planet.M_env.copy(), grp_Mes),
                            ("Rp", planet.R.copy(), grp_Rp),
                            ("disk_Mdot_p", np.interp(planet.R, grid.Rc[0:-1], disk_Mdot), grp_Mdotp)
                        ]:
                            d = grp[str(ip)]
                            d.resize(1, axis=0)
                            d[0] = val

                        if chemistry_params["on"]:
                            for js, chem in enumerate(planet.X_core):
                                d = grp_Xc[str(ip)][str(js)]
                                d.resize(1, axis=0)
                                d[0] = chem
                            for js, env in enumerate(planet.X_env):
                                d = grp_Xe[str(ip)][str(js)]
                                d.resize(1, axis=0)
                                d[0] = env

                        # Pebble accretion parameters
                        if planet_model._peb_acc:
                            M_transition = planet_model._peb_acc.M_transition(planet.R)
                            M_iso = planet_model._peb_acc.M_iso(planet.R)

                            d_mt = grp_M_transition[str(ip)]
                            d_mt.resize(1, axis=0)
                            d_mt[0] = M_transition

                            d_iso = grp_M_iso[str(ip)]
                            d_iso.resize(1, axis=0)
                            d_iso[0] = M_iso
                # Disk profiles

                # Debug puberty growth 
                eps_tot = disc.dust_frac[0] + disc.dust_frac[1]
                a_frag_t = disc._frag_limit()
                a_drift, a_frag_d = disc._drift_limit(eps_tot)

                for name, arr in [
                    ("Sigma_G", disc.Sigma_G),
                    ("Sigma_dust", disc.Sigma_D[0]),
                    ("Sigma_pebbles", disc.Sigma_D[1]),
                    ("Sigma_pebble_size", disc.grain_size[1]),
                    ("T", disc.T),
                    ("Vdrift", disc.v_drift),
                    ("disk_atom_gas_abund", disc.chem.gas.atomic_abundance().data if chemistry_params["on"] else np.zeros((Natom, nR))),
                    ("disk_mol_gas_abund", disc.chem.gas.data if chemistry_params["on"] else np.zeros((Nmol, nR))),
                    ("disk_atom_ice_abund", disc.chem.ice.atomic_abundance().data if chemistry_params["on"] else np.zeros((Natom, nR))),
                    ("disk_mol_ice_abund", disc.chem.ice.data if chemistry_params["on"] else np.zeros((Nmol, nR))),
                    ("alpha_R", disc.alpha),
                    ("psi_R", np.broadcast_to(np.asarray(getattr(disc._eos, "_psi", 0.0), dtype=float), (nR,))),
                    ("P", disc.P),
                    ("rho_mid", disc.midplane_gas_density),
                    ("nu", disc.nu),
                    ("H", disc.H),
                    ("St", np.asarray(disc.Stokes())),
                    ("Sigma_grain_size", disc.grain_size[0]),
                    ("a_frag_t", a_frag_t),
                    ("a_drift", a_drift),
                    ("a_frag_d", a_frag_d),
                                    ]:
                    d = h5f[name]
                    d.resize(1, axis=0)
                    d[0, :] = arr

                # Ice lines
                if chemistry_params["on"]:
                    ice_lines = compute_ice_lines(disc.chem, disc.grid, threshold=dust_growth_params['thresh'])
                    d = h5f["disk_ice_lines"]
                    d.resize(1, axis=0)
                    d[0, :] = ice_lines

                if config["planetesimal"]["active"]:
                    for name, arr in [
                        ("disk_planetesimal_atom_abund", disc._planetesimal.ice_abund.atomic_abundance().data if chemistry_params["on"] else np.zeros((Natom, nR))),
                        ("disk_planetesimal_mol_abund", disc._planetesimal.ice_abund.data if chemistry_params["on"] else np.zeros((Nmol, nR))),
                        ]:
                        d = h5f[name]
                        d.resize(1, axis=0)
                        d[0, :] = arr
                if config["planetesimal"]["active"]:
                    d = h5f["Sigma_planetesimals"]
                    d.resize(1, axis=0)
                    d[0, :] = disc.Sigma_D[2]

                # Torque maps
                if save_torque_maps:
                    GL0, GC0, GT0, GN0 = compute_torque_map(disc)
                    h5f["Gamma_L"].resize(1, axis=0);     h5f["Gamma_L"][0, :, :]     = GL0
                    h5f["Gamma_C"].resize(1, axis=0);     h5f["Gamma_C"][0, :, :]     = GC0
                    h5f["Gamma_T"].resize(1, axis=0);     h5f["Gamma_T"][0, :, :]     = GT0
                    h5f["Gamma_N"].resize(1, axis=0);     h5f["Gamma_N"][0, :, :]     = GN0

                # Time array
                h5f["time_snap"].resize(1, axis=0)
                h5f["time_snap"][0] = 0.0  # Myr

                # Dead-zone radius (scalar, aligned with time_snap)
                _R_dz_val = getattr(disc._eos, "_R_dz", np.nan)
                h5f["R_dz"].resize(1, axis=0)
                h5f["R_dz"][0] = float(_R_dz_val) if _R_dz_val is not None else np.nan

                # Ionization fraction at every cell, aligned with t
                xe0 = np.asarray(getattr(disc._eos, "_xe_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["xe"].resize(1, axis=0)
                h5f["xe"][0, :] = xe0
                zeta0 = np.asarray(getattr(disc._eos, "_zeta_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["zeta"].resize(1, axis=0)
                h5f["zeta"][0, :] = zeta0
                zeta_CR0 = np.asarray(getattr(disc._eos, "_zeta_CR_prev", np.full(nR, np.nan)), dtype="f8")
                zeta_XR0 = np.asarray(getattr(disc._eos, "_zeta_XR_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["zeta_CR"].resize(1, axis=0)
                h5f["zeta_CR"][0, :] = zeta_CR0
                h5f["zeta_XR"].resize(1, axis=0)
                h5f["zeta_XR"][0, :] = zeta_XR0
                eta0 = np.asarray(getattr(disc._eos, "_eta_prev", np.full(nR, np.nan)), dtype="f8")
                Lambda0 = np.asarray(getattr(disc._eos, "_Lambda_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["eta_diff"].resize(1, axis=0)
                h5f["eta_diff"][0, :] = eta0
                h5f["Lambda"].resize(1, axis=0)
                h5f["Lambda"][0, :] = Lambda0
                n_density0 = np.asarray(getattr(disc._eos, "_n_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["n_density"].resize(1, axis=0)
                h5f["n_density"][0, :] = n_density0
                NH0 = np.asarray(getattr(disc._eos, "_NH_prev", np.full(nR, np.nan)), dtype="f8")
                tau0 = np.asarray(getattr(disc._eos, "_tau_prev", np.full(nR, np.nan)), dtype="f8")
                JXR0 = np.asarray(getattr(disc._eos, "_JXR_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["NH"].resize(1, axis=0)
                h5f["NH"][0, :] = NH0
                h5f["tau_XR"].resize(1, axis=0)
                h5f["tau_XR"][0, :] = tau0
                h5f["JXR"].resize(1, axis=0)
                h5f["JXR"][0, :] = JXR0
                h5f["sigmaXR"].resize(1, axis=0)
                h5f["sigmaXR"][0] = float(getattr(disc._eos, "_sigmaXR_prev", np.nan))
                B_xe0 = np.asarray(getattr(disc._eos, "_B_xe_prev", np.full(nR, np.nan)), dtype="f8")
                C_xe0 = np.asarray(getattr(disc._eos, "_C_xe_prev", np.full(nR, np.nan)), dtype="f8")
                D_xe0 = np.asarray(getattr(disc._eos, "_D_xe_prev", np.full(nR, np.nan)), dtype="f8")
                h5f["B_xe"].resize(1, axis=0)
                h5f["B_xe"][0, :] = B_xe0
                h5f["C_xe"].resize(1, axis=0)
                h5f["C_xe"][0, :] = C_xe0
                h5f["D_xe"].resize(1, axis=0)
                h5f["D_xe"][0, :] = D_xe0

                h5f.flush()


            # Live diagnostic plot (updates in-place each iteration)
            live_plot_enabled = False
            live_update_every = 10  # refresh plot every N timesteps
            fig_live = ax_live1 = ax_live1_r = ax_live2 = None
            gas_line = dust_line = peb_line = plan_line = temp_line = opacity_line = None
            time_label = None

            def update_live_plot():
                if not live_plot_enabled:
                    return
                # Update line data
                gas_line.set_data(disc.R, disc.Sigma_G)
                dust_line.set_data(disc.R, disc.Sigma_D[0])
                peb_line.set_data(disc.R, disc.Sigma_D[1])
                if plan_line is not None and len(disc.Sigma_D) > 2:
                    plan_line.set_data(disc.R, disc.Sigma_D[2])
                temp_line.set_data(disc.R, disc.T)

                # Compute and update opacity (kappa as function of column density, T, and grain size)
                if opacity_line is not None and kappa is not None:
                    H = disc.H  # scale height
                    Sigma_dust = disc.Sigma_D[0]  # dust surface density
                    rho_mid = Sigma_dust / (np.sqrt(2*np.pi) * H)  # midplane dust density
                    grain_size = disc.grain_size[1]  # pebble grain size
                    kappa_vals = kappa(rho_mid, disc.T, grain_size)
                    opacity_line.set_data(disc.R, kappa_vals)
                    
                    # Update right-hand axis limits for opacity
                    kappa_finite = kappa_vals[np.isfinite(kappa_vals) & (kappa_vals > 0)]
                    if kappa_finite.size:
                        ax_live1_r.set_ylim(kappa_finite.min()*0.5, kappa_finite.max()*2.0)

                # Update time label (years)
                time_label.set_text(f"t = {t/(2*np.pi):.2e} yr")

                # Keep log scales and sensible limits (ignore non-positive values)
                def _finite_pos(arr):
                    arr = np.asarray(arr)
                    arr = arr[np.isfinite(arr) & (arr > 0)]
                    return arr if arr.size else np.array([1e-30])

                yvals = np.concatenate([
                    _finite_pos(disc.Sigma_G),
                    _finite_pos(disc.Sigma_D[0]),
                    _finite_pos(disc.Sigma_D[1]),
                    _finite_pos(disc.Sigma_D[2]) if (plan_line is not None and len(disc.Sigma_D) > 2) else np.array([])
                ])
                if yvals.size:
                    ymin = max(1e-6, yvals.min()*0.5)
                    ymax = yvals.max()*2.0
                    ax_live1.set_ylim(ymin, ymax)
                ax_live1.set_xlim(disc.R.min(), disc.R.max())

                tvals = _finite_pos(disc.T)
                if tvals.size:
                    ax_live2.set_ylim(tvals.min()*0.9, tvals.max()*1.1)
                ax_live2.set_xlim(disc.R.min(), disc.R.max())

                fig_live.canvas.draw()
                fig_live.canvas.flush_events()
                plt.pause(0.001)

            if live_plot_enabled:
                plt.ion()
                fig_live, (ax_live1, ax_live2) = plt.subplots(1, 2, figsize=(14, 5))

                gas_line, = ax_live1.loglog(disc.R, disc.Sigma_G, 'k-', linewidth=2, label='Gas')
                dust_line, = ax_live1.loglog(disc.R, disc.Sigma_D[0], 'b--', linewidth=2, label='Dust (grains)')
                peb_line, = ax_live1.loglog(disc.R, disc.Sigma_D[1], 'r:', linewidth=2, label='Pebbles')
                if config["planetesimal"]["active"] and len(disc.Sigma_D) > 2:
                    plan_line, = ax_live1.loglog(disc.R, disc.Sigma_D[2], 'g-.', linewidth=2, label='Planetesimals')

                ax_live1.set_xlabel('R [AU]', fontsize=12)
                ax_live1.set_ylabel('Σ [g/cm²]', fontsize=12)
                ax_live1.set_ylim(1e-3, 5e4)
                ax_live1.set_title('Surface Density (live)', fontsize=13)
                ax_live1.legend(loc='best', fontsize=10)
                ax_live1.grid(True, alpha=0.3)
                time_label = ax_live1.text(0.02, 0.95, '', transform=ax_live1.transAxes,
                                           ha='left', va='top')

                # Add secondary y-axis for opacity on left panel
                ax_live1_r = ax_live1.twinx()
                if kappa is not None:
                    H = disc.H
                    Sigma_dust = disc.Sigma_D[0]
                    rho_mid = Sigma_dust / (np.sqrt(2*np.pi) * H)
                    grain_size = disc.grain_size[1]
                    kappa_vals = kappa(rho_mid, disc.T, grain_size)
                    opacity_line, = ax_live1_r.loglog(disc.R, kappa_vals, 'm-', linewidth=2, label='κ (opacity)')
                    ax_live1_r.set_ylabel('κ [cm²/g]', fontsize=12, color='m')
                    ax_live1_r.tick_params(axis='y', labelcolor='m')
                    
                    # Add opacity to legend
                    lines1, labels1 = ax_live1.get_legend_handles_labels()
                    lines2, labels2 = ax_live1_r.get_legend_handles_labels()
                    ax_live1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10)

                temp_line, = ax_live2.loglog(disc.R, disc.T, 'k-', linewidth=2)
                ax_live2.set_xlabel('R [AU]', fontsize=12)
                ax_live2.set_ylabel('T [K]', fontsize=12)
                ax_live2.set_title('Temperature (live)', fontsize=13)
                ax_live2.grid(True, alpha=0.3)

                plt.tight_layout()
                fig_live.canvas.draw()
                fig_live.canvas.flush_events()

            # Ensure wind model reflects the initial EOS profile                #TODO check if this can be removed but might not affect performance
            if transport_params['gas_transport'] and wind_params["on"]:
                psi_profile = np.asarray(disc._eos._psi, dtype=float)
                psi_safe = np.clip(psi_profile, 1e-8, None)
                lambda_profile = 1.0 + 1.0 / ( 2.0*(1.0 - wind_params["e_rad"])*(3.0/psi_safe + 1.0) )
                disc._gas.set_wind_parameters(psi_safe, lambda_profile)

            # --------------- Main integration loop ---------------
            # Track wall-clock per step to estimate time to completion
            sim_advanced = 0.0  # total simulated time advanced (code units)
            wall_spent = 0.0    # total wall-clock time spent (seconds)
            # Cache ETA values computed each step to avoid recomputation
            last_eta_seconds = None
            last_eta_hours = 0
            last_eta_minutes = 0
            # Abort simulation if ETA exceeds threshold (hours); configurable via simulation.eta_abort_hours
            eta_abort_hours = sim_params.get('eta_abort_hours', 24)

            early_exit = False  # Flag to track early termination
            dt_min = 1.         # minimum time step; otherwise break early
            for ti in times:
                if early_exit:
                    break
                    
                while t < ti:
                    # Compute physics-limited timestep (for ETA estimation)
                    dt_physics = float('inf')
                    if transport_params['gas_transport']:
                        dt_physics = min(dt_physics, disc._gas.max_timestep(disc))
                    if transport_params['radial_drift']:
                        dt_physics = min(dt_physics, dust.max_timestep(disc))
                    
                    # Actual timestep control (constrained by snapshot time)
                    dt = min(ti - t, dt_physics)

                    # Start wall-clock timer for this iteration
                    step_start = time.time()

                    # dt-based early exit (commented out, preserved for reference)
                    # dt_min_threshold = dt_min * 2 * np.pi  # years in code units
                    # if dt < dt_min_threshold:
                    #     print(f"\n=== WARNING: Timestep too small (dt = {dt/(2*np.pi):.3e} yr) ===", file=sys.stderr)
                    #     print(f"Ending simulation early at t = {t/(2*np.pi*1e6):.6f} Myr", file=sys.stderr)
                    #     print(f"Target time was t = {times[-1]/(2*np.pi*1e6):.6f} Myr", file=sys.stderr)
                    #     early_exit = True
                    #     break

                    # ETA-based early exit: use physics timestep for projection to avoid snapshot-induced artifacts
                    if n >= 1000:
                        remaining_sim = max(times[-1] - t, 0.0)
                        avg_sec_per_step = wall_spent / max(n, 1)
                        # Use physics-limited dt for ETA, not the snapshot-constrained dt
                        dt_for_eta = dt_physics if dt_physics < float('inf') else dt
                        remaining_steps = int(np.ceil(remaining_sim / max(dt_for_eta, 1e-300))) if dt_for_eta > 0 else 0
                        eta_seconds = avg_sec_per_step * remaining_steps
                        # Cache ETA for later printing without recomputation
                        last_eta_seconds = eta_seconds
                        last_eta_hours = int(eta_seconds // 3600)
                        last_eta_minutes = int((eta_seconds % 3600) // 60)
                        if eta_seconds > eta_abort_hours * 3600:
                            print(f"\n=== WARNING: ETA {last_eta_hours:02d}::{last_eta_minutes:02d} h::m exceeds threshold ({eta_abort_hours}h) ===", file=sys.stderr)
                            print(f"Ending simulation early at t = {t/(2*np.pi*1e6):.6f} Myr with dt = {dt/(2*np.pi)} yr", file=sys.stderr)
                            print(f"Target time was t = {times[-1]/(2*np.pi*1e6):.6f} Myr", file=sys.stderr)
                            early_exit = True
                            break

                    dust_frac = getattr(disc, "dust_frac", None)
                    gas_chem, ice_chem = None, None
                    try:
                        gas_chem = disc.chem.gas.data
                        ice_chem = disc.chem.ice.data
                    except AttributeError:
                        pass

                    # gas & dust evolution
                    if transport_params['gas_transport']:
                        if disc._planetesimal:
                            disc._gas(dt, disc, [dust_frac[:-1], gas_chem, ice_chem])
                        else:
                            disc._gas(dt, disc, [dust_frac, gas_chem, ice_chem])
                    if transport_params['radial_drift']:
                        dust(dt, disc, gas_tracers=gas_chem, dust_tracers=ice_chem)

                    if diffuse is not None:
                        if gas_chem is not None:
                            gas_chem[:] += dt * diffuse(disc, gas_chem)
                        if ice_chem is not None:
                            ice_chem[:] += dt * diffuse(disc, ice_chem)
                        if dust_frac is not None:
                            if disc._planetesimal:
                                dust_frac[:2] += dt * diffuse(disc, dust_frac[:2])
                            else:
                                dust_frac[:] += dt * diffuse(disc, dust_frac[:])

                    # bounds
                    disc.Sigma[:] = np.maximum(disc.Sigma, 0)
                    disc.dust_frac[:] = np.maximum(disc.dust_frac, 0)
                    disc.dust_frac[:] /= np.maximum(disc.dust_frac.sum(0), 1.0)
                    if chemistry_params["on"]:
                        disc.chem.gas.data[:] = np.maximum(disc.chem.gas.data, 0)
                        disc.chem.ice.data[:] = np.maximum(disc.chem.ice.data, 0)

                    if disc._planetesimal:
                        disc._planetesimal.update(dt, disc, dust)

                    if chemistry_params["on"]:
                        if disc._planetesimal:
                            chemistry.update(dt, disc.T, disc.midplane_gas_density,
                                            disc.dust_frac[:-1].sum(0), disc.chem)
                        else:
                            chemistry.update(dt, disc.T, disc.midplane_gas_density,
                                            disc.dust_frac.sum(0), disc.chem)
                        disc.update_ices(disc.chem.ice)
                        # These seem to be not used (MLB change Jan 13 2026):
                        # atom_abund_ice = disc.chem.ice.atomic_abundance()
                        # atom_abund_gas = disc.chem.gas.atomic_abundance()
                        
                        # mol_abund_ice = disc.chem.ice
                        # mol_abund_gas = disc.chem.gas
                        # if disc._planetesimal and chemistry_params["on"]:
                        #     atom_abund_planetesimal = disc._planetesimal.ice_abund.atomic_abundance() 
                        #     mol_abund_planetesimal = disc._planetesimal.ice_abund 

                    if planet_params['include_planets']:
                        # Diagnostics
                        Mcore_before = planets.M_core.copy()
                        Menv_before = planets.M_env.copy()

                        planet_model.integrate(dt, planets)         # Default

                        # Collect Diagnositcs here for 3 planet case Study
                        if (n + 1) % 5 == 0:
                            Mcdot_step = (planets.M_core - Mcore_before) / (dt / yr)
                            Medot_step = (planets.M_env - Menv_before) / (dt / yr)

                            peb = planet_model._peb_acc
                            Rp = planets.R
                            Mp = planets.M_core + planets.M_env
                            St = disc.interp(Rp, disc.Stokes()[1]) #
                            epsilon = np.abs(np.diff(np.log(disc.P)) / np.diff(np.log(disc.grid.Rc)))
                            epsilon = np.insert(epsilon, 0, epsilon[0])
                            epsilon = disc.interp(Rp, epsilon)

                            M_transition = peb.M_transition(Rp, epsilon)
                            M_switch = M_transition / (8 * St)
                            Bondi_selected = Mp < M_switch
                            Mdot_Bondi = peb.Mdot_Bondi(Rp, Mp, epsilon)
                            Mdot_Hill = peb.Mdot_Hill(Rp, Mp)

                            H_peb = disc.interp(Rp, disc.Hp[1])             # AU
                            Sigma_peb = disc.interp(Rp, disc.Sigma_D[1])    # g/cm²
                            Sig_p = Sigma_peb * AU**2 / Mearth             # Earth masses/AU²

                            Omega = disc.star.Omega_k(Rp)
                            r_Hill = disc.star.r_Hill(Rp, Mp * Mearth / Msun)
                            r_eff = r_Hill * (St / 0.1)**(1/3)
                            Hill_3D_factor = np.minimum(1, r_eff * np.sqrt(np.pi/8) / H_peb)

                            delta_v = epsilon * Omega * Rp
                            r_B = G * Mp * (Mearth / Msun) / delta_v**2
                            tf = St / Omega
                            tB = r_B / delta_v
                            r_d = r_B * (tB / tf)**(-0.5)
                            rho_peb = Sig_p / (H_peb * np.sqrt(2*np.pi))
                            M_3D_to_2D = (
                                H_peb * delta_v**2 * np.sqrt(tB / tf)
                                / (G * Mearth / Msun)
                            )
                            Bondi_3D = Mp < M_3D_to_2D

                            M_iso = peb.M_iso(Rp)
                            below_isolation = Mp < M_iso
                            at_inner_edge = Rp <= disc.R[0]
                            rates = planet_model.rates

                            grain_size = disc.interp(Rp, disc.grain_size[1])  # cm
                            
                            # Write the diagnostics 
                            row = {
                                "t_yr": (t + dt) / yr,
                                "dt_yr": dt / yr,
                                "Rp": Rp,
                                "Mp": Mp,
                                "Mcore": planets.M_core,
                                "Menv": planets.M_env,
                                "St": St,
                                "epsilon": epsilon,
                                "H_peb": H_peb,
                                "Sigma_peb": Sigma_peb,
                                "r_Hill": r_Hill,
                                "r_eff": r_eff,
                                "Hill_3D_factor": Hill_3D_factor,
                                "delta_v": delta_v,
                                "r_B": r_B,
                                "tf": tf,
                                "tB": tB,
                                "r_d": r_d,
                                "rho_peb": rho_peb,
                                "M_3D_to_2D": M_3D_to_2D,
                                "Bondi_3D": Bondi_3D,
                                "M_transition": M_transition,
                                "M_switch": M_switch,
                                "Bondi_selected": Bondi_selected,
                                "M_iso": M_iso,
                                "below_isolation": below_isolation,
                                "at_inner_edge": at_inner_edge,
                                "Mdot_Bondi": Mdot_Bondi * yr,
                                "Mdot_Hill": Mdot_Hill * yr,
                                "Mcdot_step": Mcdot_step,
                                "Medot_step": Medot_step,
                                "f_pla": rates["f_pla"],
                                "grain_size": grain_size,
                            }

                            for name in (
                                "Mcdot", "Medot", "Mdot_gas",
                                "Mdot_pebble_core", "Mdot_pebble_env",
                                "Mdot_planetesimal_migration", "Mdot_planetesimal_insitu",
                            ):
                                row[name] = rates[name] * yr

                            for name, value in row.items():
                                value = np.asarray(value)
                                if name not in diag:
                                    diag.create_dataset(
                                        name,
                                        shape=(0,) + value.shape,
                                        maxshape=(None,) + value.shape,
                                        dtype=value.dtype,
                                        chunks=True,
                                    )
                                dataset = diag[name]
                                k = dataset.shape[0]
                                dataset.resize(k + 1, axis=0)
                                dataset[k] = value

                    disc.update(dt)

                    # Refresh wind model with updated EOS psi/lambda profile
                    if transport_params['gas_transport'] and wind_params["on"]:
                        psi_profile = np.asarray(disc._eos._psi, dtype=float)
                        psi_safe = np.clip(psi_profile, 1e-8, None)
                        lambda_profile = 1.0 + 1.0 / ( 2.0*(1.0 - wind_params["e_rad"])*(3.0/psi_safe + 1.0) )
                        disc._gas.set_wind_parameters(psi_safe, lambda_profile)         # updates the HybridWindModel object's psi and LambdaDW temporally and radially 
                    
                    t += dt
                    n += 1

                    # Accumulate wall-clock and simulated time for ETA
                    wall_spent += (time.time() - step_start)
                    sim_advanced += dt

                    # Live plot update every N iterations
                    if live_plot_enabled and (n % live_update_every == 0):
                        update_live_plot()

                    if (n % 1000) == 0:
                        # Use cached ETA from the per-step computation
                        eta_hours = last_eta_hours
                        eta_minutes = last_eta_minutes

                        print(f"\rNstep: {n}", flush=True)
                        print(f"\rTime: {t/(1.e6*2*np.pi)} Myr", flush=True)
                        print(f"\rdt: {dt/(2*np.pi)} yr", flush=True)
                        if hasattr(eos, "_R_dz") and (eos._R_dz is not None):
                            print(f"\rRdz: {eos._R_dz:.6g} AU", flush=True)                     # Prints out Rdz diagnostic in console during runtime
                        print(f"\rETA: {eta_hours:02d}::{eta_minutes:02d} (h::m)", flush=True)

                    # --- every 5 steps: stream per-planet series ---
                    # if planet_params['include_planets'] and (n % 5 == 0):
                    if planet_params['include_planets'] and (n % 100 == 0):
                        k = h5f["t"].shape[0]
                        for name in ["t", "disk_Mdot_star", "disk_Mass", "Tc", "Sigc", "R_dz_t", "sigmaXR"]:
                            h5f[name].resize(k + 1, axis=0)
                        h5f["xe"].resize(k + 1, axis=0)
                        h5f["zeta"].resize(k + 1, axis=0)
                        h5f["zeta_CR"].resize(k + 1, axis=0)
                        h5f["zeta_XR"].resize(k + 1, axis=0)
                        h5f["eta_diff"].resize(k + 1, axis=0)
                        h5f["Lambda"].resize(k + 1, axis=0)
                        h5f["n_density"].resize(k + 1, axis=0)
                        h5f["NH"].resize(k + 1, axis=0)
                        h5f["tau_XR"].resize(k + 1, axis=0)
                        h5f["JXR"].resize(k + 1, axis=0)
                        h5f["B_xe"].resize(k + 1, axis=0)
                        h5f["C_xe"].resize(k + 1, axis=0)
                        h5f["D_xe"].resize(k + 1, axis=0)

                        h5f["t"][k] = t / (2*np.pi)   # years
                        disk_v = disc._gas.viscous_velocity(disc, disc.Sigma)
                        disk_Mdot = -2*np.pi * disc._grid.Rc[0:-1] * disc.Sigma[0:-1] * disk_v * (AU*AU) * (yr/Msun)
                        h5f["disk_Mdot_star"][k] = disk_Mdot[0]
                        h5f["disk_Mass"][k] = disc.Mtot()
                        h5f["Tc"][k] = disc.T[0]
                        h5f["Sigc"][k] = disc.Sigma[0]
                        _R_dz_val = getattr(disc._eos, "_R_dz", np.nan)
                        h5f["R_dz_t"][k] = float(_R_dz_val) if _R_dz_val is not None else np.nan
                        xe_profile = np.asarray(getattr(disc._eos, "_xe_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["xe"][k, :] = xe_profile
                        zeta_profile = np.asarray(getattr(disc._eos, "_zeta_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["zeta"][k, :] = zeta_profile
                        h5f["zeta_CR"][k, :] = np.asarray(getattr(disc._eos, "_zeta_CR_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["zeta_XR"][k, :] = np.asarray(getattr(disc._eos, "_zeta_XR_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["eta_diff"][k, :] = np.asarray(getattr(disc._eos, "_eta_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["Lambda"][k, :] = np.asarray(getattr(disc._eos, "_Lambda_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["n_density"][k, :] = np.asarray(getattr(disc._eos, "_n_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["NH"][k, :] = np.asarray(getattr(disc._eos, "_NH_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["tau_XR"][k, :] = np.asarray(getattr(disc._eos, "_tau_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["JXR"][k, :] = np.asarray(getattr(disc._eos, "_JXR_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["sigmaXR"][k] = float(getattr(disc._eos, "_sigmaXR_prev", np.nan))
                        B_xe = np.asarray(getattr(disc._eos, "_B_xe_prev", np.full(nR, np.nan)), dtype="f8")
                        C_xe = np.asarray(getattr(disc._eos, "_C_xe_prev", np.full(nR, np.nan)), dtype="f8")
                        D_xe = np.asarray(getattr(disc._eos, "_D_xe_prev", np.full(nR, np.nan)), dtype="f8")
                        h5f["B_xe"][k, :] = B_xe
                        h5f["C_xe"][k, :] = C_xe
                        h5f["D_xe"][k, :] = D_xe

                        # Torque map movie data
                        if save_torque_movie:
                            GL, GC, GT, GN = compute_torque_map(disc)
                            k_torque = h5f["Gamma_L"].shape[0]
                            h5f["Gamma_L"].resize(k_torque + 1, axis=0)
                            h5f["Gamma_C"].resize(k_torque + 1, axis=0)
                            h5f["Gamma_T"].resize(k_torque + 1, axis=0)
                            h5f["Gamma_N"].resize(k_torque + 1, axis=0)
                            h5f["Gamma_L"][k_torque, :, :]  = GL
                            h5f["Gamma_C"][k_torque, :, :]  = GC
                            h5f["Gamma_T"][k_torque, :, :]  = GT
                            h5f["Gamma_N"][k_torque, :, :]  = GN

                        for ip, planet in enumerate(planets):
                            for name, val, grp in [
                                ("Mcs", planet.M_core.copy(), grp_Mcs),
                                ("Mes", planet.M_env.copy(), grp_Mes),
                                ("Rp", planet.R.copy(), grp_Rp),
                                ("disk_Mdot_p", np.interp(planet.R, grid.Rc[0:-1], disk_Mdot), grp_Mdotp)
                            ]:
                                d = grp[str(ip)]
                                d.resize(d.shape[0] + 1, axis=0)
                                d[-1] = val

                            # Pebble accretion parameters
                            if planet_model._peb_acc:
                                M_transition = planet_model._peb_acc.M_transition(planet.R)
                                M_iso = planet_model._peb_acc.M_iso(planet.R)

                                d_mt = grp_M_transition[str(ip)]
                                d_mt.resize(d_mt.shape[0] + 1, axis=0)
                                d_mt[-1] = M_transition

                                d_iso = grp_M_iso[str(ip)]
                                d_iso.resize(d_iso.shape[0] + 1, axis=0)
                                d_iso[-1] = M_iso

                            if chemistry_params["on"]:
                                for js, chem in enumerate(planet.X_core):
                                    d = grp_Xc[str(ip)][str(js)]
                                    d.resize(d.shape[0] + 1, axis=0)
                                    d[-1] = chem
                                for js, env in enumerate(planet.X_env):
                                    d = grp_Xe[str(ip)][str(js)]
                                    d.resize(d.shape[0] + 1, axis=0)
                                    d[-1] = env

                                # Ice lines for this planet
                                ice_lines = compute_ice_lines(disc.chem, disc.grid, threshold=dust_growth_params['thresh'])
                                d = grp_ice_lines[str(ip)]
                                d.resize(d.shape[0] + 1, axis=0)
                                d[-1, :] = ice_lines

                # --- after while loop, once per ti: snapshot disk profiles ---

                s = h5f["Sigma_G"].shape[0]
                h5f["time_snap"].resize(s + 1, axis=0);             h5f["time_snap"][s]      = t / (2*np.pi*1e6)  # Myr
                h5f["Sigma_G"].resize(s + 1, axis=0);               h5f["Sigma_G"][s, :]     = disc.Sigma_G
                h5f["Sigma_dust"].resize(s + 1, axis=0);            h5f["Sigma_dust"][s, :]  = disc.Sigma_D[0]
                h5f["Sigma_pebbles"].resize(s + 1, axis=0);         h5f["Sigma_pebbles"][s,:]= disc.Sigma_D[1]
                h5f["Sigma_pebble_size"].resize(s + 1, axis=0);     h5f["Sigma_pebble_size"][s,:] = disc.grain_size[1]

                # Debug puberty Growth 
                eps_tot = disc.dust_frac[0] + disc.dust_frac[1]
                a_frag_t = disc._frag_limit()
                a_drift, a_frag_d = disc._drift_limit(eps_tot)

                for name, arr in [
                    ("a_frag_t", a_frag_t),
                    ("a_drift", a_drift),
                    ("a_frag_d", a_frag_d),
                ]:
                    d = h5f[name]
                    d.resize(s + 1, axis=0)
                    d[s, :] = arr

                if chemistry_params["on"]:
                    h5f["disk_atom_gas_abund"].resize(s + 1, axis=0);  h5f["disk_atom_gas_abund"][s, :, :] = disc.chem.gas.atomic_abundance().data
                    h5f["disk_mol_gas_abund"].resize(s + 1, axis=0);   h5f["disk_mol_gas_abund"][s, :, :]  = disc.chem.gas.data
                    h5f["disk_atom_ice_abund"].resize(s + 1, axis=0);  h5f["disk_atom_ice_abund"][s, :, :] = disc.chem.ice.atomic_abundance().data
                    h5f["disk_mol_ice_abund"].resize(s + 1, axis=0);   h5f["disk_mol_ice_abund"][s, :, :]  = disc.chem.ice.data

                    # Ice lines
                    ice_lines = compute_ice_lines(disc.chem, disc.grid, threshold=dust_growth_params['thresh'])
                    h5f["disk_ice_lines"].resize(s + 1, axis=0)
                    h5f["disk_ice_lines"][s, :] = ice_lines

                    if config["planetesimal"]["active"]:
                        h5f["disk_planetesimal_atom_abund"].resize(s + 1, axis=0); h5f["disk_planetesimal_atom_abund"][s, :, :] = disc._planetesimal.ice_abund.atomic_abundance().data
                        h5f["disk_planetesimal_mol_abund"].resize(s + 1, axis=0);  h5f["disk_planetesimal_mol_abund"][s, :, :]  = disc._planetesimal.ice_abund.data
                if config["planetesimal"]["active"]:
                    h5f["Sigma_planetesimals"].resize(s + 1, axis=0)
                    h5f["Sigma_planetesimals"][s, :] = disc.Sigma_D[2]
                h5f["T"].resize(s + 1, axis=0);                     h5f["T"][s, :]           = disc.T
                h5f["Vdrift"].resize(s + 1, axis=0);                h5f["Vdrift"][s, :, :]    = disc.v_drift

                # Dead-zone / disc-structure diagnostics
                h5f["alpha_R"].resize(s + 1, axis=0);               h5f["alpha_R"][s, :]     = disc.alpha
                h5f["psi_R"].resize(s + 1, axis=0);                 h5f["psi_R"][s, :]       = np.broadcast_to(np.asarray(getattr(disc._eos, "_psi", 0.0), dtype=float), (nR,))
                h5f["P"].resize(s + 1, axis=0);                     h5f["P"][s, :]           = disc.P
                h5f["rho_mid"].resize(s + 1, axis=0);               h5f["rho_mid"][s, :]     = disc.midplane_gas_density
                h5f["nu"].resize(s + 1, axis=0);                    h5f["nu"][s, :]          = disc.nu
                h5f["H"].resize(s + 1, axis=0);                     h5f["H"][s, :]           = disc.H
                h5f["St"].resize(s + 1, axis=0);                    h5f["St"][s, :, :]       = np.asarray(disc.Stokes())
                h5f["Sigma_grain_size"].resize(s + 1, axis=0);      h5f["Sigma_grain_size"][s, :] = disc.grain_size[0]
                _R_dz_val = getattr(disc._eos, "_R_dz", np.nan)
                h5f["R_dz"].resize(s + 1, axis=0);                  h5f["R_dz"][s]           = float(_R_dz_val) if _R_dz_val is not None else np.nan

                # Add v_r and Mdot_r computation and save them 
                vr = disc._gas.viscous_velocity(disc, disc.Sigma)
                Sig_faces = (disc.Sigma[:-1] + disc.Sigma[1:]) / 2.0
                R_faces = (disc.grid.Rc[:-1] + disc.grid.Rc[1:]) / 2.0

                h5f["v_r"].resize(s + 1, axis=0)
                h5f["v_r"][s, :] = vr

                Mdot_r = -2.0 * np.pi * (R_faces * AU) * Sig_faces * vr * AU * (yr / Msun)
                h5f["Mdot_r"].resize(s + 1, axis=0)
                h5f["Mdot_r"][s, :] = Mdot_r

                # Torque Maps
                if save_torque_maps:
                    GL, GC, GT, GN = compute_torque_map(disc)
                    h5f["Gamma_L"].resize(s + 1, axis=0);     h5f["Gamma_L"][s, :, :]     = GL
                    h5f["Gamma_C"].resize(s + 1, axis=0);     h5f["Gamma_C"][s, :, :]     = GC
                    h5f["Gamma_T"].resize(s + 1, axis=0);     h5f["Gamma_T"][s, :, :]     = GT
                    h5f["Gamma_N"].resize(s + 1, axis=0);     h5f["Gamma_N"][s, :, :]     = GN

                h5f.flush()

            # An ETA abort must not be reported as a successful full run.
            complete = not early_exit and np.isclose(t, times[-1], rtol=1e-10, atol=1e-10)
            h5f.attrs["complete"] = bool(complete)
            h5f.attrs["final_time_yr"] = t / (2 * np.pi)
            if not complete:
                raise RuntimeError("Simulation stopped before its final requested snapshot")

        # Turn off interactive mode and keep live plot open
        if live_plot_enabled:
            plt.ioff()
            print("\n=== Live plot displayed. Close the window to end the program. ===")

    # # === Testing: Two-panel final state plot ===
    # print("\n=== Creating final state diagnostic plot ===")
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # # Left panel: Surface densities vs R
    # ax1.loglog(disc.R, disc.Sigma_G, 'k-', linewidth=2, label='Gas')
    # ax1.loglog(disc.R, disc.Sigma_D[0], 'b--', linewidth=2, label='Dust (grains)')
    # ax1.loglog(disc.R, disc.Sigma_D[1], 'r:', linewidth=2, label='Pebbles')
    # if config["planetesimal"]["active"] and len(disc.Sigma_D) > 2:
    #     ax1.loglog(disc.R, disc.Sigma_D[2], 'g-.', linewidth=2, label='Planetesimals')
    # ax1.set_xlabel('R [AU]', fontsize=12)
    # ax1.set_ylabel('Σ [g/cm²]', fontsize=12)
    # ax1.set_ylim(1e-3, 5e4)
    # ax1.set_title('Final Surface Density Profile', fontsize=13)
    # ax1.legend(loc='best', fontsize=10)
    # ax1.grid(True, alpha=0.3)
    
    # # Right panel: Temperature vs R
    # ax2.loglog(disc.R, disc.T, 'k-', linewidth=2)
    # ax2.set_xlabel('R [AU]', fontsize=12)
    # ax2.set_ylabel('T [K]', fontsize=12)
    # ax2.set_title('Final Temperature Profile', fontsize=13)
    # ax2.grid(True, alpha=0.3)
    
    # plt.tight_layout()
    # print("Displaying final state plot. Close any plot window to end the program.")
    # plt.show()  # Display and keep open both plots
    # print("Plot closed. Exiting cleanly.")

    
    

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run disc evolution model with HDF5 streaming output. "
                    "Configuration can be loaded from a JSON file and overridden via command-line arguments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default config
  python run_model_discchem_stream.py

  # Run with custom config file
  python run_model_discchem_stream.py --config my_config.json

  # Override specific parameters
  python run_model_discchem_stream.py --psi_DW 0.02 --Mdot 5e-9

  # Use environment variable for output directory
  export DISCEVOLUTION_OUTPUT=/path/to/output
  python run_model_discchem_stream.py
        """
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "DiscConfig_default.json"),
        help="Path to configuration JSON file (default: DiscConfig_default.json in script directory)"
    )
    parser.add_argument(
        "--psi_DW",
        type=float,
        default=None,
        help="Override wind parameter psi_DW"
    )
    parser.add_argument(
        "--Mdot",
        type=float,
        default=None,
        help="Override accretion rate [Msun/yr]"
    )
    parser.add_argument(
        "--M",
        type=float,
        default=None,
        help="Override disc mass [Msun]"
    )
    parser.add_argument(
        "--Rd",
        type=float,
        default=None,
        help="Override characteristic disc radius [AU]"
    )
    parser.add_argument(
        "--eta_abort_hours",
        type=float,
        default=None,
        help="Override ETA abort threshold [hours]"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory (or use DISCEVOLUTION_OUTPUT environment variable)"
    )
    
    args = parser.parse_args()
    
    # Load configuration from JSON file
    if not os.path.exists(args.config):
        print(f"ERROR: Configuration file not found: {args.config}", file=sys.stderr)
        sys.exit(1)
    
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    print(f"Loaded configuration from: {args.config}")
    
    # Apply command-line overrides
    if args.psi_DW is not None:
        config["winds"]["psi_DW"] = args.psi_DW
        print(f"Overriding psi_DW: {args.psi_DW}")
    
    if args.Mdot is not None:
        config["disc"]["Mdot"] = args.Mdot
        print(f"Overriding Mdot: {args.Mdot}")
    
    if args.M is not None:
        config["disc"]["M"] = args.M
        print(f"Overriding M: {args.M}")
    
    if args.Rd is not None:
        config["disc"]["Rd"] = args.Rd
        print(f"Overriding Rd: {args.Rd}")
    
    if args.eta_abort_hours is not None:
        config["simulation"]["eta_abort_hours"] = args.eta_abort_hours
        print(f"Overriding eta_abort_hours: {args.eta_abort_hours}")
    
    if args.output_dir is not None:
        config["simulation"]["output_dir"] = args.output_dir
        print(f"Overriding output_dir: {args.output_dir}")
    
    run_model(config, cli_output_dir=args.output_dir)
