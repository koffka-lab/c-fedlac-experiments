"""Numerical unit checks for the propositions and the supplementary proof."""
import unittest
import numpy as np
from experiment import Actor,softmax
from viability import allow

class Check(unittest.TestCase):
    def test_score_and_derivative(self):
        # Integrate over every possible draw. Compare the implemented
        # expected increment with the numerical gradient of the objective.
        g=np.random.default_rng(64)
        for n in (1,3,17,24):
            f=g.normal(size=(n,9))
            theta=g.normal(size=9)
            lam=g.uniform(size=5)
            cost=g.uniform(size=(n,5))
            reward=g.normal(size=n)
            score=reward-(cost-.8)@lam
            p=softmax(f@theta)
            grad=np.zeros(9)
            for j in range(n):
                x=Actor('C-FedLAC',j)
                x.f=f; x.theta=theta.copy(); x.critic=.38; x.dual=lam.copy()
                x.active=True; x.index=j; x.probs=p
                x.step(reward[j],cost[j])
                grad+=p[j]*(x.theta-theta)/.18
            eps=1e-5
            fd=np.array([(softmax(f@(theta+v))-softmax(f@(theta-v)))@score/(2*eps)
                         for v in eps*np.eye(9)])
            np.testing.assert_allclose(grad,fd,atol=2e-9,rtol=1e-7)

    def test_clipping(self):
        g=np.random.default_rng(500)
        costs=g.uniform(0,2.1,(900,5)); costs[250:600]=0
        x=Actor('C-FedLAC',7); x.active=False
        low=np.zeros(5);high=low.copy()
        for y in costs:
            b=x.dual+.025*(y-.8)
            low+=np.maximum(-b,0);high+=np.maximum(b-1,0)
            x.step(0.,y)
        np.testing.assert_allclose((costs-1).sum(0),(x.dual+high-low)/.025-.2*len(costs),atol=1e-9)
        self.assertTrue((high>0).all() and (low>0).all())

    def test_age_certificate(self):
        g=np.random.default_rng(5050)
        both=set()
        for t in range(200):
            rot=g.permutation(50).reshape(10,5)
            age=g.integers(0,g.integers(4,23),50)
            ids=np.stack([g.permutation(50)[:7] for _ in range(24)])
            mask=np.arange(7)<g.integers(5,8,(24,1))
            test=allow(age,ids,mask,t,rot,.30)
            candidate=np.tile(age+1,(24,1))
            i,j=np.nonzero(mask)
            candidate[i,ids[i,j]]=0
            answer=np.ones(24,bool)
            for step in range(1,21):
                candidate+=1;candidate[:,rot[(t+step)%10]]=0
                answer &= np.maximum(candidate-8,0).sum(1)<=120
            both.update(answer)
            np.testing.assert_array_equal(test,answer)
        self.assertEqual(len(both),2)

    def test_traffic_and_obstruction(self):
        self.assertAlmostEqual(4.351528*(500+50)/100,23.933404)
        g=np.random.default_rng(77)
        from itertools import combinations
        sets=np.array(list(combinations(range(10),5)))
        for _ in range(100):
            charge=np.maximum(g.integers(0,22,10)+1-8,0)
            exhaustive=charge.sum()-charge[sets].sum(1).max()
            self.assertEqual(exhaustive,np.sort(charge)[:5].sum())
if __name__=='__main__':unittest.main()
