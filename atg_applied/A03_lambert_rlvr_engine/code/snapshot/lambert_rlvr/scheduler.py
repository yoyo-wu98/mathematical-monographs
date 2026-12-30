"""Serial SPRT within a request, bounded concurrency across requests."""
import asyncio
import inspect
from dataclasses import dataclass
from fractions import Fraction
from math import exp, isfinite
from typing import Any

import numpy as np

from .bellman_sprt import Rates, crossed, solve


@dataclass(frozen=True)
class Result:
    candidate: Any
    status: str
    generations: int
    checks: int
    spent: Fraction
    posterior: float | None
    rates: Rates


class SerialPolicy:
    """Shared pure decision kernel; each candidate starts at (0,0)."""
    def __init__(self, cap, rho, rates, error=.05, max_checks=None):
        self.rates = rates
        self.rule = solve(cap, rates, rho, error=error)
        self.limit = min(max_checks or self.rule.K, self.rule.K)
        self.up = rates.up
        self.down = rates.down

    def decision(self, h, t):
        return crossed(h, t, self.rates, self.rule) or (-1 if t >= self.limit else 0)


async def _invoke(fn, *args):
    if inspect.iscoroutinefunction(fn):
        return await fn(*args)
    out = await asyncio.to_thread(fn, *args)
    return await out if inspect.isawaitable(out) else out


class VerifyScheduler:
    """gen(prompt) -> trace; verify(prompt, trace, zero_based_call) -> bool.

    A hard cap PER PROMPT, including failed invocations. No automatic retry.
    Error=None uses the large-C proof design. A probability target controls
    nominal posterior error at the upper exit, not probability of abstention.
    """
    def __init__(self, generator_fn, verifier_fn, budget, *, rates=Rates(),
                 generation_cost=1, verification_cost=1, error=.05,
                 calibration=None, fallback="abstain", max_checks=None,
                 timeout=None):
        self.gen, self.check = generator_fn, verifier_fn
        self.budget, self.gen_cost, self.bit_cost = map(
            lambda x: Fraction(str(x)), (budget, generation_cost, verification_cost))
        if self.budget < 0 or min(self.gen_cost, self.bit_cost) <= 0:
            raise ValueError("invalid charges")
        if fallback not in {"best", "abstain"}:
            raise ValueError("fallback must be best or abstain")
        if max_checks is not None and (type(max_checks) is not int or max_checks < 1):
            raise ValueError("max_checks must be a positive integer")
        if timeout is not None and not (isfinite(timeout) and timeout > 0):
            raise ValueError("invalid timeout")
        if error is not None and not 0 < error < 1:
            raise ValueError("invalid error")
        self.error, self.fallback, self.max_checks = error, fallback, max_checks
        self.rates, self.calibration, self.timeout = rates, calibration, timeout

    def run(self, prompt, *, group="default"):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(prompt, group=group))
        raise RuntimeError("in an event loop use await scheduler.arun(prompt)")

    async def arun(self, prompt, *, group="default"):
        rates = self.calibration.estimate(group) if self.calibration else self.rates
        left, births, bits = self.budget, 0, 0

        def result(reason, item=None, score=None):
            posterior = None
            if score is not None:
                x = rates.log_prior + score
                posterior = 1/(1+exp(-x)) if x >= 0 else exp(x)/(1+exp(x))
            return Result(item, reason, births, bits, self.budget-left, posterior, rates)

        if left < self.gen_cost:
            return result("abstain")
        policy = await asyncio.to_thread(
            SerialPolicy, float(left/self.gen_cost), float(self.bit_cost/self.gen_cost),
            rates, self.error, self.max_checks)
        best, best_score = None, float("-inf")
        try:
            while left >= self.gen_cost+self.bit_cost:
                left -= self.gen_cost
                births += 1
                trace = await asyncio.wait_for(_invoke(self.gen, prompt), self.timeout)
                if trace is None:
                    raise TypeError("generator returned None")
                h = t = 0
                while left >= self.bit_cost:
                    left -= self.bit_cost
                    bits += 1
                    bit = await asyncio.wait_for(
                        _invoke(self.check, prompt, trace, t), self.timeout)
                    if not isinstance(bit, (bool, np.bool_)):
                        raise TypeError("verifier must return a bool")
                    h += int(bit)
                    t += 1
                    decision = policy.decision(h, t)
                    if decision:
                        break
                # Compare terminal evidence only; don't keep a stale prefix.
                score = h*policy.up - (t-h)*policy.down
                if decision > 0:
                    return result("accepted", trace, score)
                if score > best_score:
                    best, best_score = trace, score
        except TimeoutError:
            return result("timeout")
        if best is not None and self.fallback == "best":
            return result("fallback", best, best_score)
        return result("abstain")

    async def batch(self, prompts, *, concurrency=8, group_fn=None):
        """Ordered outputs, at most concurrency active requests. Fail fast."""
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("invalid concurrency")
        jobs = iter(enumerate(prompts))
        results = {}

        async def worker():
            for i, prompt in jobs:
                group = group_fn(prompt) if group_fn else "default"
                results[i] = await self.arun(prompt, group=group)

        async with asyncio.TaskGroup() as tg:
            for _ in range(concurrency):
                tg.create_task(worker())
        return [results[i] for i in range(len(results))]


LambertBellmanScheduler = VerifyScheduler
