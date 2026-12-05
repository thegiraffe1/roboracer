"""Achievable bicycle MPC: acceleration and steering rate, no lateral actuator."""
import os
import tempfile
import time
import numpy as np
from control.map2_runtime import effective_config


class BicycleMPC:
    """State [progress, lateral error, heading error, speed, steering]."""
    def __init__(self, config, logger=None):
        self.config = effective_config(config)
        self.logger = logger
        self.N = int(config.get('horizon_nodes', 20))
        self.dt = float(config.get('dt', .05))
        self._last_x = self._last_u = None
        self.last_wall_s = None
        self._build_solver()

    def _build_solver(self):
        import casadi as ca
        from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
        self.nx, self.nu = 5, 2
        x = ca.SX.sym('x', 5)
        u = ca.SX.sym('u', 2)
        p = ca.SX.sym('p', 3)
        s, n, heading, speed, steer = (x[i] for i in range(5))
        progress = speed * ca.cos(heading) / (1 - p[0] * n)
        model = AcadosModel()
        model.name = 'map2_bicycle'
        model.x, model.u, model.p = x, u, p
        model.xdot = ca.SX.sym('xdot', 5)
        model.f_expl_expr = ca.vertcat(progress, speed * ca.sin(heading),
                                      speed * ca.tan(steer) / self.config['wheelbase'] - p[0] * progress,
                                      u[0], u[1])
        model.f_impl_expr = model.xdot - model.f_expl_expr
        model.cost_y_expr = ca.vertcat(n, heading, speed, steer, u[0], u[1])
        model.cost_y_expr_e = ca.vertcat(n, heading, speed)
        model.con_h_expr = ca.vertcat(n-p[1], -n-p[2])
        ocp = AcadosOcp()
        ocp.model = model
        ocp.parameter_values = np.array([0., .4, .4])
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = self.N * self.dt
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = self.config.get('nlp_solver_type', 'SQP_RTI')
        ocp.solver_options.nlp_solver_max_iter = int(self.config.get('nlp_solver_max_iter', 20))
        ocp.solver_options.qp_solver_iter_max = int(self.config.get('qp_solver_iter_max', 50))
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.levenberg_marquardt = 1e-4
        model.con_h_expr_e = model.con_h_expr
        ocp.cost.cost_type = ocp.cost.cost_type_e = 'NONLINEAR_LS'
        weights = [self.config.get('q_n', 100.), self.config.get('q_dphi', 30.), self.config.get('q_v', 10.)]
        ocp.cost.W = np.diag([*weights, self.config.get('steering_cost', 1.), self.config.get('acceleration_cost', 1.), self.config.get('steering_rate_cost', 4.)])
        ocp.cost.W_e = self.config.get('terminal_weight', 1.) * np.diag(weights)
        ocp.cost.yref = np.zeros(6)
        ocp.cost.yref_e = np.zeros(3)
        ocp.constraints.x0 = np.zeros(5)
        ocp.constraints.idxbu = np.array([0, 1])
        ocp.constraints.lbu = np.array([-self.config.get('max_deceleration', 2.), -self.config['steering_rate']])
        ocp.constraints.ubu = np.array([self.config.get('max_acceleration', .5), self.config['steering_rate']])
        ocp.constraints.idxbx = np.array([3, 4])
        ocp.constraints.lbx = np.array([0., -self.config['max_steering_angle']])
        ocp.constraints.ubx = np.array([30., self.config['max_steering_angle']])
        ocp.constraints.idxbx_e = ocp.constraints.idxbx.copy()
        ocp.constraints.lbx_e = ocp.constraints.lbx.copy()
        ocp.constraints.ubx_e = ocp.constraints.ubx.copy()
        ocp.constraints.lh = np.full(2, -1e9)
        ocp.constraints.uh = np.zeros(2)
        ocp.constraints.idxsh = np.array([0, 1])
        ocp.cost.Zl = np.zeros(2)
        ocp.cost.Zu = np.full(2, self.config.get('rho', 500.))
        ocp.cost.zl = ocp.cost.zu = np.zeros(2)
        ocp.constraints.lh_e = ocp.constraints.lh.copy()
        ocp.constraints.uh_e = ocp.constraints.uh.copy()
        ocp.constraints.idxsh_e = ocp.constraints.idxsh.copy()
        ocp.cost.Zl_e = ocp.cost.Zl.copy()
        ocp.cost.Zu_e = ocp.cost.Zu.copy()
        ocp.cost.zl_e = ocp.cost.zl.copy()
        ocp.cost.zu_e = ocp.cost.zu.copy()
        self._code_export_directory = tempfile.mkdtemp(prefix='map2_bicycle_')
        ocp.code_export_directory = self._code_export_directory
        self._solver = AcadosOcpSolver(ocp, json_file=os.path.join(self._code_export_directory, 'ocp.json'))
        if self.logger:
            self.logger('MAP2 bicycle MPC ready: acceleration and steering-rate inputs')

    def solve(self, x0, stage_parameters, v_refs, psi_dot_refs=None):
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (5,) or not np.isfinite(x0).all():
            raise ValueError('Bicycle MPC requires finite five-state input')
        stage_parameters = np.asarray(stage_parameters, dtype=float)
        v_refs = np.asarray(v_refs, dtype=float)
        if (stage_parameters.shape != (self.N, 3) or v_refs.shape != (self.N,)
                or not np.isfinite(stage_parameters).all() or not np.isfinite(v_refs).all()):
            raise ValueError('Bicycle MPC requires finite horizon parameters and speeds')
        solver = self._solver
        solver.set(0, 'lbx', x0)
        solver.set(0, 'ubx', x0)
        xs = np.tile(x0, (self.N+1, 1)) if self._last_x is None else np.vstack([self._last_x[1:], self._last_x[-1]])
        if self._last_x is not None:
            # Reference.project resets progress to zero every solve; shift warm-start origin too.
            xs[:, 0] -= xs[0, 0]
        us = np.zeros((self.N, 2)) if self._last_u is None else np.vstack([self._last_u[1:], self._last_u[-1]])
        for k in range(self.N):
            solver.set(k, 'x', xs[k]); solver.set(k, 'u', us[k])
            solver.set(k, 'p', stage_parameters[k])
            delta_ref = np.arctan(self.config['wheelbase'] * stage_parameters[k, 0])
            solver.set(k, 'yref', np.array([0., 0., v_refs[k], delta_ref, 0., 0.]))
        solver.set(self.N, 'x', xs[-1])
        solver.set(self.N, 'p', stage_parameters[-1])
        solver.set(self.N, 'yref', np.array([0., 0., v_refs[-1]]))
        started = time.perf_counter()
        status = int(solver.solve())
        self.last_wall_s = time.perf_counter()-started
        if status:
            self._last_x = self._last_u = None
            return np.zeros(3), None, np.zeros((self.N+1, 5)), status
        self._last_x = np.array([solver.get(k, 'x') for k in range(self.N+1)])
        self._last_u = np.array([solver.get(k, 'u') for k in range(self.N)])
        # Legacy virtual-command proxy; the live node integrates controls[:, 0].
        speed = max(0., self._last_x[1, 3])
        steer = self._last_x[1, 4]
        yaw_rate = max(speed, self.config['v_x_min']) * np.tan(steer) / self.config['wheelbase']
        return np.array([speed, 0., yaw_rate]), self._last_u.copy(), self._last_x.copy(), 0

    def reset(self):
        self._last_x = self._last_u = None
        self._solver.reset()

    def snapshot(self):
        iterate = self._solver.store_iterate_to_obj()
        return {'last_x': self._last_x, 'last_u': self._last_u,
                'iterate': {key: list(value) for key, value in iterate.__dict__.items()}}

    def restore(self, snapshot):
        from acados_template.acados_ocp_iterate import AcadosOcpIterate
        self.reset()
        self._last_x = None if snapshot['last_x'] is None else np.asarray(snapshot['last_x'])
        self._last_u = None if snapshot['last_u'] is None else np.asarray(snapshot['last_u'])
        iterate = {key: [np.asarray(row) for row in value] for key, value in snapshot['iterate'].items()}
        self._solver.load_iterate_from_obj(AcadosOcpIterate(**iterate))

    def diagnostics(self, residuals=False):
        """Solver CPU time excludes Python setters/getters and optional trace I/O."""
        result = {'solver_wall_s': self.last_wall_s}
        for field in ('time_tot', 'qp_iter', 'sqp_iter', 'qp_stat'):
            value = self._solver.get_stats(field)
            result[field] = np.asarray(value).tolist()
        if residuals:
            result['residuals'] = self._solver.get_residuals(recompute=True).tolist()
        return result
