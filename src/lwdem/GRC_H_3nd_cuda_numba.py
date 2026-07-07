#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRC_H_3nd_cuda_numba.py

GPU prototype v4 for the layered EM-LWD GRC forward kernel.

Design:
  - one CUDA thread computes one (iz, jf, ir) point;
  - each thread evaluates the same 120-point J0 and 140-point J1 filters;
  - each thread returns all 9 T-first/R-second channels in the tool frame;
  - source components are evaluated together, equivalent to GenRecCoe(Mx,My,Mz)=(1,1,1).

Important:
  This is a GPU prototype. The execution environment used to prepare this file had no CUDA device,
  validated against the CPU reference; this file is self-contained and does not import GRC_H_3nd.py.
"""

from __future__ import annotations

from typing import Sequence
import math
import cmath
import numpy as np

try:
    from numba import cuda, complex128, float64
except Exception as exc:  # pragma: no cover
    cuda = None
    complex128 = None
    float64 = None
    _NUMBA_IMPORT_ERROR = exc
else:
    _NUMBA_IMPORT_ERROR = None


MAX_STACK = 40  # max len([air/sentinel] + layers + [bottom/sentinel]) = max_layers + 2
MU0 = 4.0e-7 * math.pi
INV4PI = 1.0 / (4.0 * math.pi)


def _get_filter_constants() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return hard-coded digital-filter coefficients. Self-contained: no GRC_H_3nd.py dependency."""
    para_120 = np.array([ 9.62801364263e-07, -5.02069203805e-06,  1.25268783953e-05, -1.99324417376e-05,  2.29149033546e-05,
 -2.04737583809e-05,  1.49952002937e-05, -9.37502840980e-06,  5.20156955323e-06, -2.62939890538e-06,
  1.26550848081e-06, -5.73156151923e-07,  2.76281274155e-07, -1.09963734387e-07,  7.38038330280e-08,
 -9.31614600001e-09,  3.87247135578e-08,  2.10303178461e-08,  4.10556513877e-08,  4.13077946246e-08,
  5.68828741789e-08,  6.59543638130e-08,  8.40811858728e-08,  1.01532550003e-07,  1.26437360082e-07,
  1.54733678097e-07,  1.91218582499e-07,  2.35008851918e-07,  2.89750329490e-07,  3.56550504341e-07,
  4.39299297826e-07,  5.40794544880e-07,  6.66136379541e-07,  8.20175040653e-07,  1.01015545059e-06,
  1.24384500153e-06,  1.53187399787e-06,  1.88633707689e-06,  2.32307100992e-06,  2.86067883258e-06,
  3.52293208580e-06,  4.33827546442e-06,  5.34253613351e-06,  6.57906223200e-06,  8.10198829111e-06,
  9.97723263578e-06,  1.22867312381e-05,  1.51305855976e-05,  1.86329431672e-05,  2.29456891669e-05,
  2.82570465155e-05,  3.47973610445e-05,  4.28521099371e-05,  5.27705217882e-05,  6.49856943660e-05,
  8.00269662180e-05,  9.85515408752e-05,  1.21361571831e-04,  1.49454562334e-04,  1.84045784500e-04,
  2.26649641428e-04,  2.79106748890e-04,  3.43716968725e-04,  4.23267056591e-04,  5.21251001943e-04,
  6.41886194381e-04,  7.90483105615e-04,  9.73420647376e-04,  1.19877439042e-03,  1.47618560844e-03,
  1.81794224454e-03,  2.23860214971e-03,  2.75687537633e-03,  3.39471308297e-03,  4.18062141752e-03,
  5.14762977308e-03,  6.33918155348e-03,  7.80480111772e-03,  9.61064602702e-03,  1.18304971234e-02,
  1.45647517743e-02,  1.79219149417e-02,  2.20527911163e-02,  2.71124775541e-02,  3.33214363101e-02,
  4.08864842127e-02,  5.01074356716e-02,  6.12084049407e-02,  7.45146949048e-02,  9.00780900611e-02,
  1.07940155413e-01,  1.27267746478e-01,  1.46676027814e-01,  1.62254276550e-01,  1.68045766353e-01,
  1.52383204788e-01,  1.01214136498e-01, -2.44389126667e-03, -1.54078468398e-01, -3.03214415655e-01,
 -2.97674373379e-01,  7.93541259524e-03,  4.26273267393e-01,  1.00032384844e-01, -4.94117404043e-01,
  3.92604878741e-01, -1.90111691178e-01,  7.43654896362e-02, -2.78508428343e-02,  1.09992061155e-02,
 -4.69798719697e-03,  2.12587632706e-03, -9.81986734159e-04,  4.44992546836e-04, -1.89983519162e-04,
  7.31024164292e-05, -2.40057837293e-05,  6.23096824846e-06, -1.12363896552e-06,  1.04470606055e-07], dtype=np.float64)
    para_140 = np.array([-6.76671159511e-14,  3.39808396836e-13, -7.43411889153e-13,  8.93613024469e-13, -5.47341591896e-13,
 -5.84920181906e-14,  5.20780672883e-13, -6.92656254606e-13,  6.88908045074e-13, -6.39910528298e-13,
  5.82098912530e-13, -4.84912700478e-13,  3.54684337858e-13, -2.10855291368e-13,  1.00452749275e-13,
  5.58449957721e-15, -5.67206735175e-14,  1.09107856853e-13, -6.04067500756e-14,  8.84512134731e-14,
  2.23219818270e-15,  8.38072239207e-14,  1.23647835900e-13,  1.44351787234e-13,  2.94276480713e-13,
  3.39965995918e-13,  6.17024672340e-13,  8.25310217692e-13,  1.32560792613e-12,  1.90949961267e-12,
  2.93458179767e-12,  4.33454210095e-12,  6.55863288798e-12,  9.78324910827e-12,  1.47126365223e-11,
  2.20240108708e-11,  3.30577485691e-11,  4.95377381480e-11,  7.43047574433e-11,  1.11400535181e-10,
  1.67052734516e-10,  2.50470107577e-10,  3.75597211630e-10,  5.63165204681e-10,  8.44458166896e-10,
  1.26621795331e-09,  1.89866561359e-09,  2.84693620927e-09,  4.26886170263e-09,  6.40104325574e-09,
  9.59798498616e-09,  1.43918931885e-08,  2.15798696769e-08,  3.23584600810e-08,  4.85195105813e-08,
  7.27538583183e-08,  1.09090191748e-07,  1.63577866557e-07,  2.45275193920e-07,  3.67784458730e-07,
  5.51470341585e-07,  8.26916206192e-07,  1.23991037294e-06,  1.85921554669e-06,  2.78777669034e-06,
  4.18019870272e-06,  6.26794044911e-06,  9.39858833064e-06,  1.40925408889e-05,  2.11312291505e-05,
  3.16846342900e-05,  4.75093313246e-05,  7.12354794719e-05,  1.06810848460e-04,  1.60146590551e-04,
  2.40110903628e-04,  3.59981158972e-04,  5.39658308918e-04,  8.08925141201e-04,  1.21234066243e-03,
  1.81650387595e-03,  2.72068483151e-03,  4.07274689463e-03,  6.09135552241e-03,  9.09940027636e-03,
  1.35660714813e-02,  2.01692550906e-02,  2.98534800308e-02,  4.39060697220e-02,  6.39211368217e-02,
  9.16763946228e-02,  1.28368795114e-01,  1.73241920046e-01,  2.19830379079e-01,  2.51193131178e-01,
  2.32380049895e-01,  1.17121080205e-01, -1.17252913088e-01, -3.52148528535e-01, -2.71162871370e-01,
  2.91134747110e-01,  3.17192840623e-01, -4.93075681595e-01,  3.11223091821e-01, -1.36044122543e-01,
  5.12141261934e-02, -1.90806300761e-02,  7.57044398633e-03, -3.25432753751e-03,  1.49774676371e-03,
 -7.24569558272e-04,  3.62792644965e-04, -1.85907973641e-04,  9.67201396593e-05, -5.07744171678e-05,
  2.67510121456e-05, -1.40667136728e-05,  7.33363699547e-06, -3.75638767050e-06,  1.86344211280e-06,
 -8.71623576811e-07,  3.61028200288e-07, -1.05847108097e-07, -1.51569361490e-08,  6.67633241420e-08,
 -8.33741579804e-08,  8.31065906136e-08, -7.53457009758e-08,  6.48057680299e-08, -5.37558016587e-08,
  4.32436265303e-08, -3.37262648712e-08,  2.53558687098e-08, -1.81287021528e-08,  1.20228328586e-08,
 -7.10898040664e-09,  3.53667004588e-09, -1.36030600198e-09,  3.52544249042e-10, -4.53719284366e-11], dtype=np.float64)
    k_rho_j0 = np.array([4.0878975211111931e-09, 5.0341093718744024e-09, 6.1993376881681548e-09, 7.6342774725278213e-09,
 9.4013579287318729e-09, 1.1577458537784003e-08, 1.4257253814842044e-08, 1.7557332265750873e-08,
 2.1621268744551088e-08, 2.6625870892471263e-08, 3.2788871419084147e-08, 4.0378400889836488e-08,
 4.9724653147756575e-08, 6.1234250890976922e-08, 7.5407936402031736e-08, 9.2862357090593019e-08,
 1.1435689366230227e-07, 1.4082669811335089e-07, 1.7342337891822728e-07, 2.1356510348064289e-07,
 2.6299829762977797e-07, 3.2387362649081099e-07, 3.9883956239126981e-07, 4.9115761061505521e-07,
 6.0484420607310007e-07, 7.4484545431776492e-07, 9.1725231927043595e-07, 1.1295656197266112e-06,
 1.3910223637081706e-06, 1.7129976183274561e-06, 2.1094993991133007e-06, 2.5977781097000334e-06,
 3.1990770464657690e-06, 3.9395566199477619e-06, 4.8514325026714449e-06, 5.9743772202185293e-06,
 7.3572461638519063e-06, 9.0602031174613012e-06, 1.1157337773061333e-05, 1.3739889113773251e-05,
 1.6920214902393031e-05, 2.0836679974089051e-05, 2.5659676005722553e-05, 3.1599034660867987e-05,
 3.8913156630506625e-05, 4.7920253741977776e-05, 5.9012193240968600e-05, 7.2671546562760162e-05,
 8.9492584325048135e-05, 1.1020713096093556e-04, 1.3571640383661804e-04, 1.6713022206224422e-04,
 2.0581529083397738e-04, 2.5345466198984956e-04, 3.1212095769992217e-04, 3.8436654299701961e-04,
 4.7333457023900636e-04, 5.8289572665819168e-04, 7.1781663440474654e-04, 8.8396722958016460e-04,
 1.0885761425960963e-03, 1.3405451905634616e-03, 1.6508366641740766e-03, 2.0329502585704770e-03,
 2.5035103977954576e-03, 3.0829895052509430e-03, 3.7965986871303656e-03, 4.6753845793408664e-03,
 5.7575800778829657e-03, 7.0902677182351171e-03, 8.7314280715539341e-03, 1.0752462276233589e-02,
 1.3241298451336899e-02, 1.6306217141065189e-02, 2.0080562221956602e-02, 2.4728542227883649e-02,
 3.0452374488180056e-02, 3.7501082895323057e-02, 4.6181332062225640e-02, 5.6870769225374318e-02,
 7.0034454353283648e-02, 8.6245093276736795e-02, 1.0620795411343532e-01, 1.3079155101342113e-01,
 1.6106543016755442e-01, 1.9834670201592194e-01, 2.4425734410957473e-01, 3.0079476767238589e-01,
 3.7041871796696552e-01, 4.5615828919515727e-01, 5.6174370977659183e-01, 6.9176863152116363e-01,
 8.5188998332883992e-01, 1.0490740843512920e+00, 1.2918997241368879e+00, 1.5909313957145459e+00,
 1.9591789196806544e+00, 2.4126634559229889e+00, 2.9711145281693168e+00, 3.6588283864571411e+00,
 4.5057250518690255e+00, 5.5486500318475498e+00, 6.8329773391634117e+00, 8.4145835562770479e+00,
 1.0362278829719832e+01, 1.2760800558544485e+01, 1.5714500021743955e+01, 1.9351882336883630e+01,
 2.3831197267644697e+01, 2.9347324116732693e+01, 3.6140250241723507e+01, 4.4505512064375878e+01,
 5.4807052825150961e+01, 6.7493056478800895e+01, 8.3115446608364095e+01, 1.0235389868700948e+02,
 1.2604541037714095e+02, 1.5522071636689236e+02, 1.9114913202599752e+02, 2.3539377687143283e+02], dtype=np.float64)
    k_rho_j1 = np.array([1.2302144106095573e-08, 1.5064265245471746e-08, 1.8446547644770775e-08, 2.2588232115275815e-08,
 2.7659822310339852e-08, 3.3870103969853434e-08, 4.1474740150439744e-08, 5.0786796287296501e-08,
 6.2189628380348171e-08, 7.6152664881781725e-08, 9.3250731989089990e-08, 1.1418771792162712e-07,
 1.3982555038468312e-07, 1.7121968015683204e-07, 2.0966253157848640e-07, 2.5673670869864530e-07,
 3.1438014745490422e-07, 3.8496589605259209e-07, 4.7139980791832055e-07, 5.7724016902284573e-07,
 7.0684418435583698e-07, 8.6554735406484561e-07, 1.0598831237628316e-06, 1.2978518515037801e-06,
 1.5892501641800932e-06, 1.9460742621894672e-06, 2.3830137754996732e-06, 2.9180565020330818e-06,
 3.5732289240636463e-06, 4.3755029879885084e-06, 5.3579064775183017e-06, 6.5608826918044773e-06,
 8.0339554033345905e-06, 9.8377676380945990e-06, 1.2046578209902805e-05, 1.4751318785509783e-05,
 1.8063337332825027e-05, 2.2118982061450614e-05, 2.7085214565843333e-05, 3.3166483251339099e-05,
 4.0613140006229326e-05, 4.9731746614980326e-05, 6.0897695203996919e-05, 7.4570662274745379e-05,
 9.1313532531345462e-05, 1.1181557155322391e-04, 1.3692080127863072e-04, 1.6766274645261389e-04,
 2.0530698247104662e-04, 2.5140323621788968e-04, 3.0784918476769936e-04, 3.7696857839968111e-04,
 4.6160690406865331e-04, 5.6524852757867722e-04, 6.9216013693405149e-04, 8.4756639210153582e-04,
 1.0378650122817748e-03, 1.2708901553397220e-03, 1.5562349321213221e-03, 1.9056463328313890e-03,
 2.3335088236861499e-03, 2.8574365224058149e-03, 3.4989983310544353e-03, 4.2846058782834325e-03,
 5.2466008255250421e-03, 6.4245862990386163e-03, 7.8670572598143404e-03, 9.6333969299251098e-03,
 1.1796321463621917e-02, 1.4444873504676495e-02, 1.7688087867863196e-02, 2.1659480252281798e-02,
 2.6522543776556825e-02, 3.2477479615664648e-02, 3.9769438824274264e-02, 4.8698614643571246e-02,
 5.9632600768696649e-02, 7.3021524338335517e-02, 8.9416576636938583e-02, 1.0949270437609930e-01,
 1.3407639570311264e-01, 1.6417970482297864e-01, 2.0104191594952472e-01, 2.4618056179498549e-01,
 3.0145389691227692e-01, 3.6913739777422472e-01, 4.5201743892260443e-01, 5.5350600161926256e-01,
 6.7778113729147604e-01, 8.2995896832953064e-01, 1.0163043071149831e+00, 1.2444885639820797e+00,
 1.5239055615917563e+00, 1.8660582570718793e+00, 2.2850322923875455e+00, 2.7980758679243940e+00,
 3.4263098113507970e+00, 4.1955970736658905e+00, 5.1376074475921136e+00, 6.2911213403272281e+00,
 7.7036262739906531e+00, 9.4332718380269345e+00, 1.1551263574474385e+01, 1.4144794346866544e+01,
 1.7320633870502927e+01, 2.1209524176820025e+01, 2.5971561963052533e+01, 3.1802789406179368e+01,
 3.8943264769852881e+01, 4.7686945052693680e+01, 5.8393787523922008e+01, 7.1504568338800283e+01,
 8.7559028282307807e+01, 1.0721809265970894e+02, 1.3129108007596241e+02, 1.6076902022703422e+02,
 1.9686545232018929e+02, 2.4106638370068072e+02, 2.9519146536694853e+02, 3.6146890283002290e+02,
 4.4262718622545253e+02, 5.4200741599614253e+02, 6.6370084833691715e+02, 8.1271732283138829e+02,
 9.9519150606075755e+02, 1.2186354417610403e+03, 1.4922478044396214e+03, 1.8272925877134633e+03,
 2.2375628170995683e+03, 2.7399483772500539e+03, 3.3551313297771608e+03, 4.1084373463087795e+03,
 5.0308783083211847e+03, 6.1604289951935434e+03, 7.5435904188041523e+03, 9.2373041635692098e+03,
 1.1311296540914220e+04, 1.3850949061642792e+04, 1.6960813396968675e+04, 2.0768915531097413e+04], dtype=np.float64)
    return para_120, para_140, k_rho_j0, k_rho_j1

def _prepare_extended_model(
    sigma_h: Sequence[float],
    sigma_v: Sequence[float],
    interfaces_z_user: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Prepare fixed-length arrays for the CUDA kernel."""
    sh = np.asarray(sigma_h, dtype=np.float64).ravel()
    sv = np.asarray(sigma_v, dtype=np.float64).ravel()
    if sh.size == 0 or sv.size == 0 or sh.size != sv.size:
        raise ValueError("sigma_h and sigma_v must be non-empty arrays with equal length.")
    if np.any(sh <= 0.0) or np.any(sv <= 0.0):
        raise ValueError("All conductivities must be positive.")

    d0 = sorted([float(x) for x in interfaces_z_user], reverse=True)
    d_unique: list[float] = []
    for v in d0:
        if len(d_unique) == 0 or abs(v - d_unique[-1]) > 0.0:
            d_unique.append(v)

    # Original GenRecCoe uses two different logical lengths:
    #   sigma = [0] + L layer conductivities + [0]  -> length L+2
    #   d     = [1e10] + (L-1 interfaces) + [-1e10] -> length L+1
    # Keeping these lengths separate is essential; otherwise a false extra interface
    # at z=0 is introduced for the shallowest half-space.
    n_sigma = int(sh.size + 2)
    n_d = int(sh.size + 1)
    if n_sigma > MAX_STACK:
        raise ValueError(f"Too many layers for current MAX_STACK={MAX_STACK}: got n_sigma={n_sigma}.")
    if len(d_unique) != sh.size - 1:
        raise ValueError(
            f"interfaces_z_user must have L-1 entries after duplicate removal; "
            f"got {len(d_unique)} for L={sh.size}."
        )

    sigma_h_ext = np.zeros(MAX_STACK, dtype=np.float64)
    sigma_v_ext = np.zeros(MAX_STACK, dtype=np.float64)
    lamda_ext = np.zeros(MAX_STACK, dtype=np.float64)
    d_ext = np.zeros(MAX_STACK, dtype=np.float64)

    d_ext[0] = 1.0e10
    for i, v in enumerate(d_unique, start=1):
        d_ext[i] = v
    d_ext[n_d - 1] = -1.0e10

    for i in range(sh.size):
        j = i + 1
        sigma_h_ext[j] = float(sh[i])
        sigma_v_ext[j] = float(sv[i])
        lamda_ext[j] = math.sqrt(float(sh[i] / sv[i]))

    return sigma_h_ext, sigma_v_ext, lamda_ext, d_ext, n_sigma, n_d


if cuda is not None:

    @cuda.jit(device=True)
    def _locate_layer(d_ext, n_d, z):
        loc = 0
        for idx in range(MAX_STACK - 1):
            if idx < n_d - 1:
                if d_ext[idx] > z and z >= d_ext[idx + 1]:
                    loc = idx + 1
        return loc


    @cuda.jit(device=True)
    def _zero_complex_1d(a, n):
        for i in range(MAX_STACK):
            if i < n:
                a[i] = 0.0 + 0.0j


    @cuda.jit(device=True)
    def _recurrence_components(
        rho,
        k_rho,
        theta,
        omega,
        sigma_h_ext,
        sigma_v_ext,
        lamda_ext,
        d_ext,
        n_sigma,
        n_d,
        z0,
        z,
        out13,
    ):
        """
        Fill out13 with:
          0 hxx_j0, 1 hxy_j0, 2 hyx_j0, 3 hyy_j0, 4 hzz_j0,
          5 hxx_j1, 6 hxy_j1, 7 hxz_j1, 8 hyx_j1, 9 hyy_j1,
          10 hyz_j1, 11 hzx_j1, 12 hzy_j1.
        """
        m = _locate_layer(d_ext, n_d, z0)
        n = _locate_layer(d_ext, n_d, z)

        k_h_z = cuda.local.array(MAX_STACK, dtype=complex128)
        k_v_z = cuda.local.array(MAX_STACK, dtype=complex128)
        ref_g = cuda.local.array((MAX_STACK, 6), dtype=complex128)
        ref_x = cuda.local.array((MAX_STACK, 6), dtype=complex128)
        trans_x = cuda.local.array((MAX_STACK, 6), dtype=complex128)
        amp_u = cuda.local.array((MAX_STACK, 3), dtype=complex128)
        amp_d = cuda.local.array((MAX_STACK, 3), dtype=complex128)
        ff = cuda.local.array(3, dtype=complex128)
        f_dz = cuda.local.array(3, dtype=complex128)

        for i in range(MAX_STACK):
            k_h_z[i] = 0.0 + 0.0j
            k_v_z[i] = 0.0 + 0.0j
            for j in range(6):
                ref_g[i, j] = 0.0 + 0.0j
                ref_x[i, j] = 0.0 + 0.0j
                trans_x[i, j] = 0.0 + 0.0j
            for j in range(3):
                amp_u[i, j] = 0.0 + 0.0j
                amp_d[i, j] = 0.0 + 0.0j

        for i in range(3):
            ff[i] = 0.0 + 0.0j
            f_dz[i] = 0.0 + 0.0j
        for i in range(13):
            out13[i] = 0.0 + 0.0j

        for i in range(MAX_STACK):
            if 1 <= i < n_sigma - 1:
                k_h_z[i] = cmath.sqrt(1j * omega * MU0 * sigma_h_ext[i] - k_rho * k_rho)
                k_v_z[i] = cmath.sqrt(1j * omega * MU0 * sigma_v_ext[i] - k_rho * k_rho)

        # Local reflection/transmission coefficients.
        for i in range(MAX_STACK):
            if 1 <= i < n_d - 1:
                den_h = k_h_z[i + 1] + k_h_z[i]
                ref_x[i, 0] = (k_h_z[i] - k_h_z[i + 1]) / den_h
                ref_x[i, 2] = ref_x[i, 0]

                den_tm = lamda_ext[i + 1] * sigma_v_ext[i + 1] * k_v_z[i] + lamda_ext[i] * sigma_v_ext[i] * k_v_z[i + 1]
                ref_x[i, 4] = (lamda_ext[i + 1] * sigma_v_ext[i + 1] * k_v_z[i] - lamda_ext[i] * sigma_v_ext[i] * k_v_z[i + 1]) / den_tm
                ref_x[i, 1] = -ref_x[i, 0]
                ref_x[i, 3] = -ref_x[i, 2]
                ref_x[i, 5] = -ref_x[i, 4]

                trans_x[i, 0] = 2.0 * k_h_z[i + 1] / den_h
                trans_x[i, 1] = 2.0 * k_h_z[i] / den_h
                trans_x[i, 2] = 2.0 * k_h_z[i] / den_h
                trans_x[i, 3] = 2.0 * k_h_z[i + 1] / den_h
                trans_x[i, 4] = 2.0 * lamda_ext[i] * sigma_v_ext[i] * k_v_z[i + 1] / den_tm
                trans_x[i, 5] = 2.0 * lamda_ext[i + 1] * sigma_v_ext[i + 1] * k_v_z[i] / den_tm

        # Generalized reflection coefficients: downward-looking modes.
        for i in range(MAX_STACK):
            if 1 <= i < n_d - 1:
                e_h = cmath.exp(2.0j * k_h_z[i + 1] * (d_ext[i] - d_ext[i + 1]))
                ref_g[i, 0] = (ref_x[i, 0] + ref_g[i + 1, 0] * e_h) / (1.0 + ref_x[i, 0] * ref_g[i + 1, 0] * e_h)
                ref_g[i, 2] = (ref_x[i, 2] + ref_g[i + 1, 2] * e_h) / (1.0 + ref_x[i, 2] * ref_g[i + 1, 2] * e_h)
                e_v = cmath.exp(2.0j * lamda_ext[i + 1] * k_v_z[i + 1] * (d_ext[i] - d_ext[i + 1]))
                ref_g[i, 4] = (ref_x[i, 4] + ref_g[i + 1, 4] * e_v) / (1.0 + ref_x[i, 4] * ref_g[i + 1, 4] * e_v)

        # Generalized reflection coefficients: upward-looking modes.
        for ii in range(MAX_STACK):
            i = n_d - 2 - ii
            if 1 <= i < n_d - 1:
                e_h = cmath.exp(2.0j * k_h_z[i] * (d_ext[i - 1] - d_ext[i]))
                ref_g[i, 1] = (ref_x[i, 1] + ref_g[i - 1, 1] * e_h) / (1.0 + ref_x[i, 1] * ref_g[i - 1, 1] * e_h)
                ref_g[i, 3] = (ref_x[i, 3] + ref_g[i - 1, 3] * e_h) / (1.0 + ref_x[i, 3] * ref_g[i - 1, 3] * e_h)
                e_v = cmath.exp(2.0j * lamda_ext[i] * k_v_z[i] * (d_ext[i - 1] - d_ext[i]))
                ref_g[i, 5] = (ref_x[i, 5] + ref_g[i - 1, 5] * e_v) / (1.0 + ref_x[i, 5] * ref_g[i - 1, 5] * e_v)

        # Source-layer amplitudes.
        amp_u[m, 0] = (1.0 + ref_g[m, 0] * cmath.exp(2.0j * k_h_z[m] * (z0 - d_ext[m]))) / (
            1.0 - ref_g[m - 1, 1] * ref_g[m, 0] * cmath.exp(2.0j * k_h_z[m] * (d_ext[m - 1] - d_ext[m]))
        )
        amp_u[m, 1] = (1.0 - ref_g[m, 2] * cmath.exp(2.0j * k_h_z[m] * (z0 - d_ext[m]))) / (
            1.0 - ref_g[m - 1, 3] * ref_g[m, 2] * cmath.exp(2.0j * k_h_z[m] * (d_ext[m - 1] - d_ext[m]))
        )
        amp_u[m, 2] = (1.0 + ref_g[m, 4] * cmath.exp(2.0j * lamda_ext[m] * k_v_z[m] * (z0 - d_ext[m]))) / (
            1.0 - ref_g[m - 1, 5] * ref_g[m, 4] * cmath.exp(2.0j * lamda_ext[m] * k_v_z[m] * (d_ext[m - 1] - d_ext[m]))
        )

        amp_d[m, 0] = (1.0 + ref_g[m - 1, 1] * cmath.exp(2.0j * k_h_z[m] * (d_ext[m - 1] - z0))) / (
            1.0 - ref_g[m - 1, 1] * ref_g[m, 0] * cmath.exp(2.0j * k_h_z[m] * (d_ext[m - 1] - d_ext[m]))
        )
        amp_d[m, 1] = (-1.0 + ref_g[m - 1, 3] * cmath.exp(2.0j * k_h_z[m] * (d_ext[m - 1] - z0))) / (
            1.0 - ref_g[m - 1, 3] * ref_g[m, 2] * cmath.exp(2.0j * k_h_z[m] * (d_ext[m - 1] - d_ext[m]))
        )
        amp_d[m, 2] = (1.0 + ref_g[m - 1, 5] * cmath.exp(2.0j * lamda_ext[m] * k_v_z[m] * (d_ext[m - 1] - z0))) / (
            1.0 - ref_g[m - 1, 5] * ref_g[m, 4] * cmath.exp(2.0j * lamda_ext[m] * k_v_z[m] * (d_ext[m - 1] - d_ext[m]))
        )

        # Upward amplitudes.
        if m - 1 > 0:
            amp_u[m - 1, 0] = amp_u[m, 0] * trans_x[m - 1, 1] * cmath.exp(1j * k_h_z[m] * (d_ext[m - 1] - z0)) / (
                1.0 - ref_x[m - 1, 0] * ref_g[m - 2, 1] * cmath.exp(2.0j * k_h_z[m - 1] * (d_ext[m - 2] - d_ext[m - 1]))
            )
            amp_u[m - 1, 1] = amp_u[m, 1] * trans_x[m - 1, 3] * cmath.exp(1j * k_h_z[m] * (d_ext[m - 1] - z0)) / (
                1.0 - ref_x[m - 1, 2] * ref_g[m - 2, 3] * cmath.exp(2.0j * k_h_z[m - 1] * (d_ext[m - 2] - d_ext[m - 1]))
            )
            amp_u[m - 1, 2] = amp_u[m, 2] * trans_x[m - 1, 5] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (d_ext[m - 1] - z0)) / (
                1.0 - ref_x[m - 1, 4] * ref_g[m - 2, 5] * cmath.exp(2.0j * lamda_ext[m - 1] * k_v_z[m - 1] * (d_ext[m - 2] - d_ext[m - 1]))
            )
            if m - 2 > 0:
                for ii in range(MAX_STACK):
                    i = m - 2 - ii
                    if i > 0:
                        amp_u[i, 0] = amp_u[i + 1, 0] * trans_x[i, 1] * cmath.exp(1j * k_h_z[i + 1] * (d_ext[i] - d_ext[i + 1])) / (
                            1.0 - ref_x[i, 0] * ref_g[i - 1, 1] * cmath.exp(2.0j * k_h_z[i] * (d_ext[i - 1] - d_ext[i]))
                        )
                        amp_u[i, 1] = amp_u[i + 1, 1] * trans_x[i, 3] * cmath.exp(1j * k_h_z[i + 1] * (d_ext[i] - d_ext[i + 1])) / (
                            1.0 - ref_x[i, 2] * ref_g[i - 1, 3] * cmath.exp(2.0j * k_h_z[i] * (d_ext[i - 1] - d_ext[i]))
                        )
                        amp_u[i, 2] = amp_u[i + 1, 2] * trans_x[i, 5] * cmath.exp(1j * lamda_ext[i + 1] * k_v_z[i + 1] * (d_ext[i] - d_ext[i + 1])) / (
                            1.0 - ref_x[i, 4] * ref_g[i - 1, 5] * cmath.exp(2.0j * lamda_ext[i] * k_v_z[i] * (d_ext[i - 1] - d_ext[i]))
                        )

        # Downward amplitudes.
        if m + 1 < n_sigma - 1:
            amp_d[m + 1, 0] = amp_d[m, 0] * trans_x[m, 0] * cmath.exp(1j * k_h_z[m] * (z0 - d_ext[m])) / (
                1.0 - ref_x[m, 1] * ref_g[m + 1, 0] * cmath.exp(2.0j * k_h_z[m + 1] * (d_ext[m] - d_ext[m + 1]))
            )
            amp_d[m + 1, 1] = amp_d[m, 1] * trans_x[m, 2] * cmath.exp(1j * k_h_z[m] * (z0 - d_ext[m])) / (
                1.0 - ref_x[m, 3] * ref_g[m + 1, 2] * cmath.exp(2.0j * k_h_z[m + 1] * (d_ext[m] - d_ext[m + 1]))
            )
            amp_d[m + 1, 2] = amp_d[m, 2] * trans_x[m, 4] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z0 - d_ext[m])) / (
                1.0 - ref_x[m, 5] * ref_g[m + 1, 4] * cmath.exp(2.0j * lamda_ext[m + 1] * k_v_z[m + 1] * (d_ext[m] - d_ext[m + 1]))
            )
            if m + 2 < n_sigma - 1:
                for i in range(MAX_STACK):
                    if m + 2 <= i < n_sigma - 1:
                        amp_d[i, 0] = amp_d[i - 1, 0] * trans_x[i - 1, 0] * cmath.exp(1j * k_h_z[i - 1] * (d_ext[i - 2] - d_ext[i - 1])) / (
                            1.0 - ref_x[i - 1, 1] * ref_g[i, 0] * cmath.exp(2.0j * k_h_z[i] * (d_ext[i - 1] - d_ext[i]))
                        )
                        amp_d[i, 1] = amp_d[i - 1, 1] * trans_x[i - 1, 2] * cmath.exp(1j * k_h_z[i - 1] * (d_ext[i - 2] - d_ext[i - 1])) / (
                            1.0 - ref_x[i - 1, 3] * ref_g[i, 2] * cmath.exp(2.0j * k_h_z[i] * (d_ext[i - 1] - d_ext[i]))
                        )
                        amp_d[i, 2] = amp_d[i - 1, 2] * trans_x[i - 1, 4] * cmath.exp(1j * lamda_ext[i - 1] * k_v_z[i - 1] * (d_ext[i - 2] - d_ext[i - 1])) / (
                            1.0 - ref_x[i - 1, 5] * ref_g[i, 4] * cmath.exp(2.0j * lamda_ext[i] * k_v_z[i] * (d_ext[i - 1] - d_ext[i]))
                        )

        # Receiver-layer propagation terms.
        if n == m:
            if z > z0:
                ff[0] = amp_u[m, 0] * (cmath.exp(1j * k_h_z[m] * (z - z0)) + ref_g[m - 1, 1] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                f_dz[0] = amp_u[m, 0] * (1j * k_h_z[m] * cmath.exp(1j * k_h_z[m] * (z - z0)) - 1j * k_h_z[m] * ref_g[m - 1, 1] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                ff[1] = amp_u[m, 1] * (cmath.exp(1j * k_h_z[m] * (z - z0)) + ref_g[m - 1, 3] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                f_dz[1] = amp_u[m, 1] * (1j * k_h_z[m] * cmath.exp(1j * k_h_z[m] * (z - z0)) - 1j * k_h_z[m] * ref_g[m - 1, 3] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                ff[2] = amp_u[m, 2] * (cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z - z0)) + ref_g[m - 1, 5] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                f_dz[2] = amp_u[m, 2] * (1j * lamda_ext[m] * k_v_z[m] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z - z0)) - 1j * lamda_ext[m] * k_v_z[m] * ref_g[m - 1, 5] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
            else:
                if z == z0:
                    ff[0] = amp_u[m, 0] * (cmath.exp(1j * k_h_z[m] * (z - z0)) + ref_g[m - 1, 1] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                    f_dz[0] = amp_u[m, 0] * (-1j * k_h_z[m] * ref_g[m - 1, 1] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                    ff[1] = amp_d[m, 1] * (ref_g[m, 2] * cmath.exp(1j * k_h_z[m] * (z - 2.0 * d_ext[m] + z0))) + amp_u[m, 1] * (ref_g[m - 1, 3] * cmath.exp(1j * k_h_z[m] * (2.0 * d_ext[m - 1] - z - z0)))
                    f_dz[1] = amp_d[m, 1] * (-1j * k_h_z[m] * cmath.exp(-1j * k_h_z[m] * (z - z0)) + 1j * k_h_z[m] * ref_g[m, 2] * cmath.exp(1j * k_h_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    ff[2] = amp_d[m, 2] * (cmath.exp(-1j * lamda_ext[m] * k_v_z[m] * (z - z0)) + ref_g[m, 4] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    f_dz[2] = amp_d[m, 2] * (1j * lamda_ext[m] * k_v_z[m] * ref_g[m, 4] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z - 2.0 * d_ext[m] + z0)))
                else:
                    ff[0] = amp_d[m, 0] * (cmath.exp(-1j * k_h_z[m] * (z - z0)) + ref_g[m, 0] * cmath.exp(1j * k_h_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    f_dz[0] = amp_d[m, 0] * (-1j * k_h_z[m] * cmath.exp(-1j * k_h_z[m] * (z - z0)) + 1j * k_h_z[m] * ref_g[m, 0] * cmath.exp(1j * k_h_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    ff[1] = amp_d[m, 1] * (cmath.exp(-1j * k_h_z[m] * (z - z0)) + ref_g[m, 2] * cmath.exp(1j * k_h_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    f_dz[1] = amp_d[m, 1] * (-1j * k_h_z[m] * cmath.exp(-1j * k_h_z[m] * (z - z0)) + 1j * k_h_z[m] * ref_g[m, 2] * cmath.exp(1j * k_h_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    ff[2] = amp_d[m, 2] * (cmath.exp(-1j * lamda_ext[m] * k_v_z[m] * (z - z0)) + ref_g[m, 4] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z - 2.0 * d_ext[m] + z0)))
                    f_dz[2] = amp_d[m, 2] * (-1j * lamda_ext[m] * k_v_z[m] * cmath.exp(-1j * lamda_ext[m] * k_v_z[m] * (z - z0)) + 1j * lamda_ext[m] * k_v_z[m] * ref_g[m, 4] * cmath.exp(1j * lamda_ext[m] * k_v_z[m] * (z - 2.0 * d_ext[m] + z0)))
        else:
            if n < m:
                ff[0] = amp_u[n, 0] * (cmath.exp(1j * k_h_z[n] * (z - d_ext[n])) + ref_g[n - 1, 1] * cmath.exp(1j * k_h_z[n] * (2.0 * d_ext[n - 1] - z - d_ext[n])))
                f_dz[0] = amp_u[n, 0] * (1j * k_h_z[n] * cmath.exp(1j * k_h_z[n] * (z - d_ext[n])) - 1j * k_h_z[n] * ref_g[n - 1, 1] * cmath.exp(1j * k_h_z[n] * (2.0 * d_ext[n - 1] - z - d_ext[n])))
                ff[1] = amp_u[n, 1] * (cmath.exp(1j * k_h_z[n] * (z - d_ext[n])) + ref_g[n - 1, 3] * cmath.exp(1j * k_h_z[n] * (2.0 * d_ext[n - 1] - z - d_ext[n])))
                f_dz[1] = amp_u[n, 1] * (1j * k_h_z[n] * cmath.exp(1j * k_h_z[n] * (z - d_ext[n])) - 1j * k_h_z[n] * ref_g[n - 1, 3] * cmath.exp(1j * k_h_z[n] * (2.0 * d_ext[n - 1] - z - d_ext[n])))
                ff[2] = amp_u[n, 2] * (cmath.exp(1j * lamda_ext[n] * k_v_z[n] * (z - d_ext[n])) + ref_g[n - 1, 5] * cmath.exp(1j * lamda_ext[n] * k_v_z[n] * (2.0 * d_ext[n - 1] - z - d_ext[n])))
                f_dz[2] = amp_u[n, 2] * (1j * lamda_ext[n] * k_v_z[n] * cmath.exp(1j * lamda_ext[n] * k_v_z[n] * (z - d_ext[n])) - 1j * lamda_ext[n] * k_v_z[n] * ref_g[n - 1, 5] * cmath.exp(1j * lamda_ext[n] * k_v_z[n] * (2.0 * d_ext[n - 1] - z - d_ext[n])))
            else:
                ff[0] = amp_d[n, 0] * (cmath.exp(-1j * k_h_z[n] * (z - d_ext[n - 1])) + ref_g[n, 0] * cmath.exp(1j * k_h_z[n] * (z - 2.0 * d_ext[n] + d_ext[n - 1])))
                f_dz[0] = amp_d[n, 0] * (-1j * k_h_z[n] * cmath.exp(-1j * k_h_z[n] * (z - d_ext[n - 1])) + 1j * k_h_z[n] * ref_g[n, 0] * cmath.exp(1j * k_h_z[n] * (z - 2.0 * d_ext[n] + d_ext[n - 1])))
                ff[1] = amp_d[n, 1] * (cmath.exp(-1j * k_h_z[n] * (z - d_ext[n - 1])) + ref_g[n, 2] * cmath.exp(1j * k_h_z[n] * (z - 2.0 * d_ext[n] + d_ext[n - 1])))
                f_dz[1] = amp_d[n, 1] * (-1j * k_h_z[n] * cmath.exp(-1j * k_h_z[n] * (z - d_ext[n - 1])) + 1j * k_h_z[n] * ref_g[n, 2] * cmath.exp(1j * k_h_z[n] * (z - 2.0 * d_ext[n] + d_ext[n - 1])))
                ff[2] = amp_d[n, 2] * (cmath.exp(-1j * lamda_ext[n] * k_v_z[n] * (z - d_ext[n - 1])) + ref_g[n, 4] * cmath.exp(1j * lamda_ext[n] * k_v_z[n] * (z - 2.0 * d_ext[n] + d_ext[n - 1])))
                f_dz[2] = amp_d[n, 2] * (-1j * lamda_ext[n] * k_v_z[n] * cmath.exp(-1j * lamda_ext[n] * k_v_z[n] * (z - d_ext[n - 1])) + 1j * lamda_ext[n] * k_v_z[n] * ref_g[n, 4] * cmath.exp(1j * lamda_ext[n] * k_v_z[n] * (z - 2.0 * d_ext[n] + d_ext[n - 1])))

        ct = math.cos(theta)
        st = math.sin(theta)
        c2t = math.cos(2.0 * theta)
        s2t = math.sin(2.0 * theta)
        khn = k_h_z[n]
        kvn = k_v_z[n]
        lamn = lamda_ext[n]
        kr2 = k_rho * k_rho
        common = -f_dz[1] + 1j * (kr2 + khn * khn) * ff[2] / (lamn * kvn)

        out13[0] = INV4PI * (ct * ct * k_rho * f_dz[1] + st * st * 1j * k_rho * (kr2 + khn * khn) * ff[2] / (lamn * kvn))
        out13[1] = INV4PI * st * ct * (k_rho * f_dz[1] - 1j * k_rho * (kr2 + khn * khn) * ff[2] / (lamn * kvn))
        out13[2] = INV4PI * st * ct * (k_rho * f_dz[1] - 1j * k_rho * (kr2 + khn * khn) * ff[2] / (lamn * kvn))
        out13[3] = INV4PI * st * st * k_rho * f_dz[1] + INV4PI * ct * ct * 1j * k_rho * (kr2 + khn * khn) * ff[2] / (lamn * kvn)
        out13[4] = INV4PI * 1j * k_rho * kr2 * ff[0] / khn

        out13[5] = INV4PI * c2t * (1.0 / rho) * common
        out13[6] = INV4PI * s2t * (1.0 / rho) * common
        out13[7] = INV4PI * ct * kr2 * ff[1]
        out13[8] = INV4PI * s2t * (1.0 / rho) * common
        out13[9] = -INV4PI * c2t * (1.0 / rho) * common
        out13[10] = INV4PI * st * kr2 * ff[1]
        out13[11] = -INV4PI * ct * 1j * kr2 * f_dz[0] / khn
        out13[12] = -INV4PI * st * 1j * kr2 * f_dz[0] / khn


    @cuda.jit(device=True)
    def _calculation_point(
        rho,
        theta,
        omega,
        sigma_h_ext,
        sigma_v_ext,
        lamda_ext,
        d_ext,
        n_sigma,
        n_d,
        z0,
        z,
        para120,
        para140,
        krho_j0,
        krho_j1,
        out9,
    ):
        tmp = cuda.local.array(13, dtype=complex128)

        hxx0 = 0.0 + 0.0j
        hxy0 = 0.0 + 0.0j
        hyx0 = 0.0 + 0.0j
        hyy0 = 0.0 + 0.0j
        hzz = 0.0 + 0.0j
        hxx1 = 0.0 + 0.0j
        hxy1 = 0.0 + 0.0j
        hxz = 0.0 + 0.0j
        hyx1 = 0.0 + 0.0j
        hyy1 = 0.0 + 0.0j
        hyz = 0.0 + 0.0j
        hzx = 0.0 + 0.0j
        hzy = 0.0 + 0.0j

        for k in range(120):
            _recurrence_components(rho, krho_j0[k] / rho, theta, omega, sigma_h_ext, sigma_v_ext, lamda_ext, d_ext, n_sigma, n_d, z0, z, tmp)
            w = para120[k] / rho
            hxx0 += tmp[0] * w
            hxy0 += tmp[1] * w
            hyx0 += tmp[2] * w
            hyy0 += tmp[3] * w
            hzz += tmp[4] * w

        for k in range(140):
            _recurrence_components(rho, krho_j1[k] / rho, theta, omega, sigma_h_ext, sigma_v_ext, lamda_ext, d_ext, n_sigma, n_d, z0, z, tmp)
            w = para140[k] / rho
            hxx1 += tmp[5] * w
            hxy1 += tmp[6] * w
            hxz += tmp[7] * w
            hyx1 += tmp[8] * w
            hyy1 += tmp[9] * w
            hyz += tmp[10] * w
            hzx += tmp[11] * w
            hzy += tmp[12] * w

        out9[0] = hxx0 + hxx1
        out9[1] = hxy0 + hxy1
        out9[2] = hxz
        out9[3] = hyx0 + hyx1
        out9[4] = hyy0 + hyy1
        out9[5] = hyz
        out9[6] = hzx
        out9[7] = hzy
        out9[8] = hzz


    @cuda.jit
    def _forward_3t3r_kernel(
        freqs,
        zT_arr,
        xR_arr,
        zR_arr,
        inc_arr,
        theta_form,
        yR_value,
        eps_rho,
        use_tool_rotation,
        sigma_h_ext,
        sigma_v_ext,
        lamda_ext,
        d_ext,
        n_sigma,
        n_d,
        para120,
        para140,
        krho_j0,
        krho_j1,
        out,
    ):
        idx = cuda.grid(1)
        nz = zT_arr.shape[0]
        nf = freqs.shape[0]
        nr = xR_arr.shape[1]
        total = nz * nf * nr
        if idx >= total:
            return

        ir = idx % nr
        t = idx // nr
        jf = t % nf
        iz = t // nf

        xR = xR_arr[iz, ir]
        yR = yR_value
        zT = zT_arr[iz]
        zR = zR_arr[iz, ir]
        inc = inc_arr[iz]
        freq = freqs[jf]
        rho = math.sqrt(xR * xR + yR * yR)
        if rho < eps_rho:
            rho = eps_rho
        theta_az = math.atan2(yR, xR)
        uT = zT
        uR = zR - xR * math.tan(theta_form)
        omega = 2.0 * math.pi * freq

        earth = cuda.local.array(9, dtype=complex128)
        tool = cuda.local.array(9, dtype=complex128)
        _calculation_point(rho, theta_az, omega, sigma_h_ext, sigma_v_ext, lamda_ext, d_ext, n_sigma, n_d, uT, uR, para120, para140, krho_j0, krho_j1, earth)

        if use_tool_rotation != 0:
            c = math.cos(inc)
            s = math.sin(inc)
            # R = [[c,0,-s],[0,1,0],[s,0,c]], H_tool = R H R^T.
            r00 = c
            r01 = 0.0
            r02 = -s
            r10 = 0.0
            r11 = 1.0
            r12 = 0.0
            r20 = s
            r21 = 0.0
            r22 = c
            # unrolled 3x3 multiply A = R H
            a00 = r00 * earth[0] + r01 * earth[3] + r02 * earth[6]
            a01 = r00 * earth[1] + r01 * earth[4] + r02 * earth[7]
            a02 = r00 * earth[2] + r01 * earth[5] + r02 * earth[8]
            a10 = r10 * earth[0] + r11 * earth[3] + r12 * earth[6]
            a11 = r10 * earth[1] + r11 * earth[4] + r12 * earth[7]
            a12 = r10 * earth[2] + r11 * earth[5] + r12 * earth[8]
            a20 = r20 * earth[0] + r21 * earth[3] + r22 * earth[6]
            a21 = r20 * earth[1] + r21 * earth[4] + r22 * earth[7]
            a22 = r20 * earth[2] + r21 * earth[5] + r22 * earth[8]
            # H_tool = A R^T; columns of R^T are rows of R.
            tool[0] = a00 * r00 + a01 * r01 + a02 * r02
            tool[1] = a00 * r10 + a01 * r11 + a02 * r12
            tool[2] = a00 * r20 + a01 * r21 + a02 * r22
            tool[3] = a10 * r00 + a11 * r01 + a12 * r02
            tool[4] = a10 * r10 + a11 * r11 + a12 * r12
            tool[5] = a10 * r20 + a11 * r21 + a12 * r22
            tool[6] = a20 * r00 + a21 * r01 + a22 * r02
            tool[7] = a20 * r10 + a21 * r11 + a22 * r12
            tool[8] = a20 * r20 + a21 * r21 + a22 * r22
        else:
            for ic in range(9):
                tool[ic] = earth[ic]

        for ic in range(9):
            out[iz, jf, ir, ic] = tool[ic]


def forward_3t3r_cuda(
    *,
    freqs_hz: Sequence[float],
    zT_user: Sequence[float],
    xR_user: np.ndarray,
    zR_user: np.ndarray,
    well_incl_rad: Sequence[float],
    sigma_h: Sequence[float],
    sigma_v: Sequence[float],
    interfaces_z_user: Sequence[float],
    theta_form_rad: float = 0.0,
    yR_user: float = 0.0,
    eps_rho: float = 1e-6,
    use_tool_rotation: bool = True,
    threads_per_block: int = 128,
) -> np.ndarray:
    """
    Batch GPU forward for a single layered model.

    Returns
    -------
    out : complex128 ndarray, shape (Nz, Nf, Nr, 9)
        Channel order: TxRx, TxRy, TxRz, TyRx, TyRy, TyRz, TzRx, TzRy, TzRz.
    """
    if cuda is None:
        raise ImportError(f"numba.cuda could not be imported: {_NUMBA_IMPORT_ERROR}")
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available on this Python environment. Run this on the CUDA workstation.")

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    zT = np.asarray(zT_user, dtype=np.float64).ravel()
    xR = np.asarray(xR_user, dtype=np.float64)
    zR = np.asarray(zR_user, dtype=np.float64)
    inc = np.asarray(well_incl_rad, dtype=np.float64).ravel()

    if freqs.size == 0 or zT.size == 0:
        raise ValueError("freqs_hz and zT_user must be non-empty.")
    if xR.shape != zR.shape or xR.ndim != 2 or xR.shape[0] != zT.size:
        raise ValueError("xR_user and zR_user must both have shape (Nz, Nr).")
    if inc.size != zT.size:
        raise ValueError("well_incl_rad must have length Nz.")

    sigma_h_ext, sigma_v_ext, lamda_ext, d_ext, n_sigma, n_d = _prepare_extended_model(sigma_h, sigma_v, interfaces_z_user)
    para120, para140, krho_j0, krho_j1 = _get_filter_constants()

    out = np.empty((zT.size, freqs.size, xR.shape[1], 9), dtype=np.complex128)

    d_freqs = cuda.to_device(freqs)
    d_zT = cuda.to_device(zT)
    d_xR = cuda.to_device(xR)
    d_zR = cuda.to_device(zR)
    d_inc = cuda.to_device(inc)
    d_sh = cuda.to_device(sigma_h_ext)
    d_sv = cuda.to_device(sigma_v_ext)
    d_lam = cuda.to_device(lamda_ext)
    d_d = cuda.to_device(d_ext)
    d_p120 = cuda.to_device(para120)
    d_p140 = cuda.to_device(para140)
    d_kj0 = cuda.to_device(krho_j0)
    d_kj1 = cuda.to_device(krho_j1)
    d_out = cuda.device_array_like(out)

    total = int(zT.size * freqs.size * xR.shape[1])
    blocks = (total + int(threads_per_block) - 1) // int(threads_per_block)
    _forward_3t3r_kernel[blocks, int(threads_per_block)](
        d_freqs,
        d_zT,
        d_xR,
        d_zR,
        d_inc,
        float(theta_form_rad),
        float(yR_user),
        float(eps_rho),
        1 if use_tool_rotation else 0,
        d_sh,
        d_sv,
        d_lam,
        d_d,
        int(n_sigma),
        int(n_d),
        d_p120,
        d_p140,
        d_kj0,
        d_kj1,
        d_out,
    )
    d_out.copy_to_host(out)
    return out


# -----------------------------
# Batch-model CUDA forward (v4-corrected)
# -----------------------------
def _prepare_extended_model_batch(
    sigma_h_batch: np.ndarray,
    sigma_v_batch: np.ndarray,
    interfaces_z_user_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Prepare extended fixed-length model arrays for a batch of layered models.

    This follows the original GenRecCoe indexing exactly:
      sigma = [0] + L layers + [0]          -> n_sigma = L + 2
      d     = [1e10] + L-1 interfaces + [-1e10] -> n_d = L + 1
    """
    shb = np.asarray(sigma_h_batch, dtype=np.float64)
    svb = np.asarray(sigma_v_batch, dtype=np.float64)
    zbb = np.asarray(interfaces_z_user_batch, dtype=np.float64)
    if shb.ndim != 2 or svb.ndim != 2 or shb.shape != svb.shape:
        raise ValueError("sigma_h_batch and sigma_v_batch must both have shape (Nmodel, L).")
    nm, L = shb.shape
    if nm <= 0 or L <= 0:
        raise ValueError("sigma batches must be non-empty.")
    if zbb.ndim != 2 or zbb.shape[0] != nm or zbb.shape[1] != max(L - 1, 0):
        raise ValueError("interfaces_z_user_batch must have shape (Nmodel, L-1).")
    if np.any(shb <= 0.0) or np.any(svb <= 0.0):
        raise ValueError("All conductivities must be positive.")

    n_sigma = int(L + 2)
    n_d = int(L + 1)
    if n_sigma > MAX_STACK:
        raise ValueError(f"Too many layers for current MAX_STACK={MAX_STACK}: got n_sigma={n_sigma}.")

    sigma_h_ext_b = np.zeros((nm, MAX_STACK), dtype=np.float64)
    sigma_v_ext_b = np.zeros((nm, MAX_STACK), dtype=np.float64)
    lamda_ext_b = np.zeros((nm, MAX_STACK), dtype=np.float64)
    d_ext_b = np.zeros((nm, MAX_STACK), dtype=np.float64)

    for im in range(nm):
        d0 = sorted([float(x) for x in zbb[im]], reverse=True)
        d_unique: list[float] = []
        for v in d0:
            if len(d_unique) == 0 or abs(v - d_unique[-1]) > 0.0:
                d_unique.append(v)
        if len(d_unique) != L - 1:
            raise ValueError(
                f"interfaces_z_user_batch row {im} must have L-1 entries after duplicate removal; "
                f"got {len(d_unique)} for L={L}."
            )

        d_ext_b[im, 0] = 1.0e10
        for i, v in enumerate(d_unique, start=1):
            d_ext_b[im, i] = v
        d_ext_b[im, n_d - 1] = -1.0e10

        for i in range(L):
            j = i + 1
            sigma_h_ext_b[im, j] = float(shb[im, i])
            sigma_v_ext_b[im, j] = float(svb[im, i])
            lamda_ext_b[im, j] = math.sqrt(float(shb[im, i] / svb[im, i]))

    return sigma_h_ext_b, sigma_v_ext_b, lamda_ext_b, d_ext_b, n_sigma, n_d


if cuda is not None:

    @cuda.jit
    def _forward_3t3r_model_batch_kernel(
        freqs,
        zT_arr,
        xR_arr,
        zR_arr,
        inc_arr,
        theta_form_arr,
        yR_value,
        eps_rho,
        use_tool_rotation,
        sigma_h_ext_b,
        sigma_v_ext_b,
        lamda_ext_b,
        d_ext_b,
        n_sigma,
        n_d,
        para120,
        para140,
        krho_j0,
        krho_j1,
        out,
    ):
        idx = cuda.grid(1)
        nm = theta_form_arr.shape[0]
        nz = zT_arr.shape[0]
        nf = freqs.shape[0]
        nr = xR_arr.shape[1]
        one_model_total = nz * nf * nr
        total = nm * one_model_total
        if idx >= total:
            return

        im = idx // one_model_total
        rem = idx - im * one_model_total
        ir = rem % nr
        t = rem // nr
        jf = t % nf
        iz = t // nf

        sh_loc = cuda.local.array(MAX_STACK, dtype=float64)
        sv_loc = cuda.local.array(MAX_STACK, dtype=float64)
        lam_loc = cuda.local.array(MAX_STACK, dtype=float64)
        d_loc = cuda.local.array(MAX_STACK, dtype=float64)
        for kk in range(MAX_STACK):
            sh_loc[kk] = sigma_h_ext_b[im, kk]
            sv_loc[kk] = sigma_v_ext_b[im, kk]
            lam_loc[kk] = lamda_ext_b[im, kk]
            d_loc[kk] = d_ext_b[im, kk]

        xR = xR_arr[iz, ir]
        yR = yR_value
        zT = zT_arr[iz]
        zR = zR_arr[iz, ir]
        inc = inc_arr[iz]
        freq = freqs[jf]
        theta_form = theta_form_arr[im]
        rho = math.sqrt(xR * xR + yR * yR)
        if rho < eps_rho:
            rho = eps_rho
        theta_az = math.atan2(yR, xR)
        uT = zT
        uR = zR - xR * math.tan(theta_form)
        omega = 2.0 * math.pi * freq

        earth = cuda.local.array(9, dtype=complex128)
        tool = cuda.local.array(9, dtype=complex128)
        _calculation_point(rho, theta_az, omega, sh_loc, sv_loc, lam_loc, d_loc, n_sigma, n_d, uT, uR, para120, para140, krho_j0, krho_j1, earth)

        if use_tool_rotation != 0:
            c = math.cos(inc)
            s = math.sin(inc)
            r00 = c
            r01 = 0.0
            r02 = -s
            r10 = 0.0
            r11 = 1.0
            r12 = 0.0
            r20 = s
            r21 = 0.0
            r22 = c
            a00 = r00 * earth[0] + r01 * earth[3] + r02 * earth[6]
            a01 = r00 * earth[1] + r01 * earth[4] + r02 * earth[7]
            a02 = r00 * earth[2] + r01 * earth[5] + r02 * earth[8]
            a10 = r10 * earth[0] + r11 * earth[3] + r12 * earth[6]
            a11 = r10 * earth[1] + r11 * earth[4] + r12 * earth[7]
            a12 = r10 * earth[2] + r11 * earth[5] + r12 * earth[8]
            a20 = r20 * earth[0] + r21 * earth[3] + r22 * earth[6]
            a21 = r20 * earth[1] + r21 * earth[4] + r22 * earth[7]
            a22 = r20 * earth[2] + r21 * earth[5] + r22 * earth[8]
            tool[0] = a00 * r00 + a01 * r01 + a02 * r02
            tool[1] = a00 * r10 + a01 * r11 + a02 * r12
            tool[2] = a00 * r20 + a01 * r21 + a02 * r22
            tool[3] = a10 * r00 + a11 * r01 + a12 * r02
            tool[4] = a10 * r10 + a11 * r11 + a12 * r12
            tool[5] = a10 * r20 + a11 * r21 + a12 * r22
            tool[6] = a20 * r00 + a21 * r01 + a22 * r02
            tool[7] = a20 * r10 + a21 * r11 + a22 * r12
            tool[8] = a20 * r20 + a21 * r21 + a22 * r22
        else:
            for ic in range(9):
                tool[ic] = earth[ic]

        for ic in range(9):
            out[im, iz, jf, ir, ic] = tool[ic]


def forward_3t3r_cuda_model_batch(
    *,
    freqs_hz: Sequence[float],
    zT_user: Sequence[float],
    xR_user: np.ndarray,
    zR_user: np.ndarray,
    well_incl_rad: Sequence[float],
    sigma_h_batch: np.ndarray,
    sigma_v_batch: np.ndarray,
    interfaces_z_user_batch: np.ndarray,
    theta_form_rad_batch: Sequence[float],
    yR_user: float = 0.0,
    eps_rho: float = 1e-6,
    use_tool_rotation: bool = True,
    threads_per_block: int = 128,
) -> np.ndarray:
    """Batch GPU forward for multiple layered models.

    Returns
    -------
    out : complex128 ndarray, shape (Nmodel, Nz, Nf, Nr, 9)
        Channel order: TxRx, TxRy, TxRz, TyRx, TyRy, TyRz, TzRx, TzRy, TzRz.
    """
    if cuda is None:
        raise ImportError(f"numba.cuda could not be imported: {_NUMBA_IMPORT_ERROR}")
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available on this Python environment. Run this on the CUDA workstation.")

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    zT = np.asarray(zT_user, dtype=np.float64).ravel()
    xR = np.asarray(xR_user, dtype=np.float64)
    zR = np.asarray(zR_user, dtype=np.float64)
    inc = np.asarray(well_incl_rad, dtype=np.float64).ravel()
    theta_batch = np.asarray(theta_form_rad_batch, dtype=np.float64).ravel()

    if freqs.size == 0 or zT.size == 0:
        raise ValueError("freqs_hz and zT_user must be non-empty.")
    if xR.shape != zR.shape or xR.ndim != 2 or xR.shape[0] != zT.size:
        raise ValueError("xR_user and zR_user must both have shape (Nz, Nr).")
    if inc.size != zT.size:
        raise ValueError("well_incl_rad must have length Nz.")
    if theta_batch.size == 0:
        raise ValueError("theta_form_rad_batch must be non-empty.")

    sigma_h_ext_b, sigma_v_ext_b, lamda_ext_b, d_ext_b, n_sigma, n_d = _prepare_extended_model_batch(
        sigma_h_batch, sigma_v_batch, interfaces_z_user_batch
    )
    if sigma_h_ext_b.shape[0] != theta_batch.size:
        raise ValueError("theta_form_rad_batch length must match Nmodel.")

    para120, para140, krho_j0, krho_j1 = _get_filter_constants()
    nm = theta_batch.size
    out = np.empty((nm, zT.size, freqs.size, xR.shape[1], 9), dtype=np.complex128)

    d_freqs = cuda.to_device(freqs)
    d_zT = cuda.to_device(zT)
    d_xR = cuda.to_device(xR)
    d_zR = cuda.to_device(zR)
    d_inc = cuda.to_device(inc)
    d_theta = cuda.to_device(theta_batch)
    d_sh = cuda.to_device(sigma_h_ext_b)
    d_sv = cuda.to_device(sigma_v_ext_b)
    d_lam = cuda.to_device(lamda_ext_b)
    d_d = cuda.to_device(d_ext_b)
    d_p120 = cuda.to_device(para120)
    d_p140 = cuda.to_device(para140)
    d_kj0 = cuda.to_device(krho_j0)
    d_kj1 = cuda.to_device(krho_j1)
    d_out = cuda.device_array_like(out)

    total = int(nm * zT.size * freqs.size * xR.shape[1])
    blocks = (total + int(threads_per_block) - 1) // int(threads_per_block)
    _forward_3t3r_model_batch_kernel[blocks, int(threads_per_block)](
        d_freqs,
        d_zT,
        d_xR,
        d_zR,
        d_inc,
        d_theta,
        float(yR_user),
        float(eps_rho),
        1 if use_tool_rotation else 0,
        d_sh,
        d_sv,
        d_lam,
        d_d,
        int(n_sigma),
        int(n_d),
        d_p120,
        d_p140,
        d_kj0,
        d_kj1,
        d_out,
    )
    d_out.copy_to_host(out)
    return out
