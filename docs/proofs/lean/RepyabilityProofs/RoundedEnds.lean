import RepyabilityProofs.WarmSpares

/-!
# Several units running, and spares that differ

The group of `WarmSpares.lean`, but the spares need not be alike. Each place ends at a time, and
here each of those times is rounded as it is made, down or up to a grid, say.

`RoundedEndsProof.lean` proves that rounding them down gives a group that ends no later than the
true one, and rounding them up one that ends no sooner. On a grid there are only so many times, so
that both can be worked out by adding up, and the true reliability is between the two.
-/

namespace Repyability.Spares

variable {k : ℕ} [NeZero k]

/-- As `warmOrNot`, with the time at which the place ends rounded by `r`. -/
noncomputable def rounded (r : ℝ → ℝ) (κ : ℝ) (c : ℝ × Bool) (x : ℝ × Bool × Bool) : ℝ × Bool :=
  (r (warmOrNot κ c x).1, (warmOrNot κ c x).2)

/-- When a group ends whose first units end at the times `y`. -/
noncomputable def groupEnds (r : ℝ → ℝ) (κ : ℝ) (s : ℕ) (y : Fin k → ℝ)
    (x : Fin s → ℝ × Bool × Bool) : ℝ :=
  life Prod.fst (rounded r κ) s (fun i => (r (y i), false)) x

end Repyability.Spares
