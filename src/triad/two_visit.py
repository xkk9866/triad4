"""Exact Gaussian random-intercept marginalization for two observed reports per person."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


STATES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
STATE_AVERAGE = STATES.mean(axis=1)
STATE_DIFFERENCE = STATES[:, 1] - STATES[:, 0]


def pair_terms(theta, reports, condition, evidence, prior, strength):
    """Return likelihood, intent log prior, score gradient, and conditional state probabilities.

    The first K parameters are condition logits, followed by the report intercept mean,
    positive state shift, log observation SD, intercept variance and evidence weight.
    The two columns may have different condition orders for different people.
    """
    b = theta[:-5]
    mu, beta, log_sigma, intercept_variance, eta = theta[-5:]
    residual_variance = np.exp(2 * log_sigma)
    average_variance = residual_variance / 2 + intercept_variance
    difference_variance = 2 * residual_variance
    average_residual = reports.mean(axis=1)[:, None] - mu - beta * STATE_AVERAGE
    difference_residual = (reports[:, 1] - reports[:, 0])[:, None] - beta * STATE_DIFFERENCE
    logits = b[condition] + eta * evidence
    log_state = logits @ STATES.T - np.logaddexp(0, logits).sum(axis=1, keepdims=True)
    log_report = (-np.log(2*np.pi) - .5*(np.log(average_variance*difference_variance)
                  + average_residual**2/average_variance + difference_residual**2/difference_variance))
    joint = log_state + log_report
    normalizer = logsumexp(joint, axis=1)
    probability = np.exp(joint - normalizer[:, None])
    posterior = probability @ STATES
    residual = posterior - expit(logits)
    grad_average = (average_residual**2/average_variance-1)/(2*average_variance)
    grad_difference = (difference_residual**2/difference_variance-1)/(2*difference_variance)
    observed = np.bincount(condition.ravel(), minlength=len(b)) > 0
    intended = np.isfinite(prior) & observed
    penalty = strength * (prior[intended]*b[intended]-np.logaddexp(0,b[intended])).sum()
    grad_b = np.bincount(condition.ravel(), weights=residual.ravel(), minlength=len(b))
    grad_b[intended] += strength*(prior[intended]-expit(b[intended]))
    grad = np.r_[grad_b,
                 (probability*average_residual/average_variance).sum(),
                 (probability*(average_residual*STATE_AVERAGE/average_variance
                             +difference_residual*STATE_DIFFERENCE/difference_variance)).sum(),
                 (probability*residual_variance*(grad_average+4*grad_difference)).sum(),
                 (probability*grad_average).sum(), (residual*evidence).sum()]
    return normalizer.sum(), penalty, grad, posterior


class TwoVisitLikelihood:
    """Exact four-allocation likelihood on complete, paired observations."""
    @staticmethod
    def row_pairs(subj, reports):
        subj = np.asarray(subj, dtype=int)
        if not len(subj) or not np.all(np.isfinite(reports)) or np.min(subj) < 0:
            return None
        if not np.all(np.bincount(subj) == 2):
            return None
        return np.argsort(subj, kind='stable').reshape(-1, 2)

    def __init__(self, idx, cond, q, p0, a, eta0, learn_eta):
        self.idx = idx
        self.condition = np.asarray(cond, int)[idx]
        self.prior = np.asarray(p0, float)
        self.strength = a
        self.learn_eta = learn_eta
        self.initial_eta = expit(-1.) if learn_eta else eta0
        q = np.asarray(q, float)[idx]
        spread = np.ptp(q)
        self.scale = 10.**np.ceil(np.log10(spread)) if spread > 0 else 1.
        # Avoid catastrophic cancellation for reports expressed relative to a large arbitrary origin.
        self.origin = float(q.mean()) if np.abs(q.mean()) > 10*self.scale else 0.
        self.reports = (q - self.origin)/self.scale
        self.theta = None

    def initial(self):
        q = self.reports
        within = max((q-q.mean(axis=1,keepdims=True)).std(),1e-3*(q.std()+1e-9),1e-6)
        between = max(q.mean(axis=1).std(),.25*within)
        p = np.clip(np.nan_to_num(self.prior, nan=.5), .02, .98)
        return np.r_[np.log(p/(1-p)),q.mean()-.5*within,within,np.log(within),between**2,self.initial_eta]

    def evidence(self, d):
        return np.zeros_like(self.reports) if d is None else np.asarray(d,float)[self.idx]

    def fit(self, d, initial, maxiter, tol):
        evidence = self.evidence(d)
        def objective(theta):
            ll, penalty, grad, _ = pair_terms(theta,self.reports,self.condition,evidence,self.prior,self.strength)
            return -(ll+penalty), -grad
        eta_bounds = (0.,1.) if d is not None and self.learn_eta else (initial[-1],initial[-1])
        # The finite variance floor covers samples with an unbounded zero-noise optimum.
        bounds = [(None,None)]*(len(self.prior)+1) + [(0.,None),(-20.,5.),(0.,None),eta_bounds]
        result = minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=bounds,
                          options={'maxiter':max(1,maxiter),'ftol':min(tol,1e-13),
                                   'gtol':1e-8,'maxls':100})
        # Respect an explicit iteration cap as the quadrature optimizer does.
        # A finite capped iterate is usable; a failed line search is reported.
        if (not result.success and result.status != 1) or not np.isfinite(result.fun):
            raise RuntimeError(f'Two-visit marginal likelihood optimization failed: {result.message}')
        self.theta = result.x
        ll, penalty, _, _ = pair_terms(self.theta,self.reports,self.condition,evidence,self.prior,self.strength)
        return float(ll-self.reports.size*np.log(self.scale)), float(penalty)

    def posterior(self, d, use_report):
        evidence = self.evidence(d)
        b = self.theta[:-5]
        mu,beta,log_sigma,tau2,eta = self.theta[-5:]
        rho = expit(b[self.condition] + eta*evidence)
        reorder = np.argsort(self.idx.ravel())
        rho = rho.ravel()[reorder]
        if not use_report:
            return dict(gamma=rho, rho=rho, alpha=None)
        _,_,_,gamma = pair_terms(self.theta,self.reports,self.condition,evidence,self.prior,self.strength)
        sigma2 = np.exp(2*log_sigma)
        alpha = (sigma2*mu + tau2*(self.reports-beta*gamma).sum(axis=1))/(sigma2+2*tau2)
        return dict(gamma=gamma.ravel()[reorder],rho=rho,alpha=alpha*self.scale+self.origin)

    def data_loglik(self, d):
        ll,_,_,_ = pair_terms(self.theta,self.reports,self.condition,self.evidence(d),self.prior,self.strength)
        return float(ll-self.reports.size*np.log(self.scale))
