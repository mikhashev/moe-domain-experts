/-! Decision rules of Protocol B (`train/PREREG.md`, "Set-up" and "The reading"),
and the answer table `train/rule.py` is tested against.

Losses and margins are in basis points of a nat (10,000 = 1.0000 nat, so 0.01 = 100 and
0.02 = 200). Exact 16-group sign-flip p-values have denominator 2^16 = 65,536, so
`p <= 0.05 / 3` (`1 / 60`) is `60 * pNum <= 65,536` (`pNum <= 1092`) and `p <= 0.05`
(`1 / 20`) is `20 * pNum <= 65,536` (`pNum <= 3276`). No Mathlib:
`lean --run spec/RuleSpec.lean > spec/rule_table.csv` is the whole build. -/
namespace RuleSpec

def marginBp : Int := 100
def workGainBp : Int := 200
def harmLimitBp : Int := 100
def twoPow16 : Nat := 65536

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Experts kept in a layer of size `count` under C0 share `num / den`. -/
def c0Keep (count num den : Nat) : Nat := ceilDiv (count * num) den

def isBetter (meanBp : Int) (pNum : Nat) : Prop :=
  meanBp ≥ marginBp ∧ 60 * pNum ≤ twoPow16

def isAsGood (ciLowBp ciHighBp : Int) : Prop :=
  -marginBp ≤ ciLowBp ∧ ciHighBp ≤ marginBp

instance (meanBp : Int) (pNum : Nat) : Decidable (isBetter meanBp pNum) := by
  unfold isBetter; infer_instance

instance (ciLowBp ciHighBp : Int) : Decidable (isAsGood ciLowBp ciHighBp) := by
  unfold isAsGood; infer_instance

/-- Draft 4 overlap witness: as separate tests, `isBetter` and `isAsGood` both hold
on a valid interval (`ciLow <= mean <= ciHigh`) at zero spread (`mean = 0.01`). -/
theorem draft4_verdicts_overlap :
    ∃ (meanBp ciLowBp ciHighBp : Int) (pNum : Nat),
      ciLowBp ≤ meanBp ∧ meanBp ≤ ciHighBp ∧
      isBetter meanBp pNum ∧ isAsGood ciLowBp ciHighBp :=
  ⟨100, 100, 100, 1, by decide, by decide, by decide, by decide⟩

inductive Verdict where
  | undecided
  | asGood
  | better
  deriving DecidableEq, Repr

def Verdict.label : Verdict → String
  | .undecided => "undecided"
  | .asGood => "as good"
  | .better => "better"

/-- Draft 5 single verdict for `d = g(MAP) - g(X)` on one split: `better` is checked
before `as good`, so `(se = 0, mean = 0.01)` gives `better`. -/
def compareVerdict (meanBp ciLowBp ciHighBp : Int) (pNum : Nat) : Verdict :=
  if isBetter meanBp pNum then
    .better
  else if isAsGood ciLowBp ciHighBp then
    .asGood
  else
    .undecided

/-- Cross-split rule: a statement holds only where validation and test agree. -/
def agreeVerdict (valV testV : Verdict) : Verdict :=
  if valV = testV then valV else .undecided

/-- Statement 1: `L(MAP) - L(served) <= -0.02` on the domain with `p <= 0.05`. -/
def trainingWorks (meanLossDiffBp : Int) (pNum : Nat) : Bool :=
  decide (meanLossDiffBp ≤ -workGainBp ∧ 20 * pNum ≤ twoPow16)

/-- Statement 3: one-sided 95% upper bound of `L(A) - L(served) <= 0.01`. -/
def noHarmDomain (upper95Bp : Int) : Bool :=
  decide (upper95Bp ≤ harmLimitBp)

theorem tie_at_margin_zero_spread_is_better (pNum : Nat) (hp : 60 * pNum ≤ twoPow16) :
    compareVerdict marginBp marginBp marginBp pNum = .better := by
  simp [compareVerdict, isBetter, marginBp, twoPow16] at *; omega

theorem draft5_as_good_is_never_better (meanBp ciLowBp ciHighBp : Int) (pNum : Nat) :
    compareVerdict meanBp ciLowBp ciHighBp pNum = .asGood → ¬ isBetter meanBp pNum := by
  unfold compareVerdict; split <;> simp_all

theorem better_iff_margin_and_p (meanBp ciLowBp ciHighBp : Int) (pNum : Nat) :
    compareVerdict meanBp ciLowBp ciHighBp pNum = .better ↔ isBetter meanBp pNum := by
  unfold compareVerdict
  split <;> simp_all
  split <;> simp_all

theorem as_good_iff_within_margin_and_not_better (meanBp ciLowBp ciHighBp : Int) (pNum : Nat) :
    compareVerdict meanBp ciLowBp ciHighBp pNum = .asGood ↔
      (¬ isBetter meanBp pNum ∧ isAsGood ciLowBp ciHighBp) := by
  unfold compareVerdict
  split <;> simp_all

theorem agree_better_iff_both_better (v t : Verdict) :
    agreeVerdict v t = .better ↔ (v = .better ∧ t = .better) := by
  cases v <;> cases t <;> decide

theorem agree_as_good_iff_both_as_good (v t : Verdict) :
    agreeVerdict v t = .asGood ↔ (v = .asGood ∧ t = .asGood) := by
  cases v <;> cases t <;> decide

theorem agree_symm (v t : Verdict) : agreeVerdict v t = agreeVerdict t v := by
  cases v <;> cases t <;> decide

theorem training_works_iff (diffBp : Int) (pNum : Nat) :
    trainingWorks diffBp pNum = true ↔ (diffBp ≤ -workGainBp ∧ 20 * pNum ≤ twoPow16) := by
  simp [trainingWorks]

theorem no_harm_iff (u95Bp : Int) :
    noHarmDomain u95Bp = true ↔ u95Bp ≤ harmLimitBp := by
  simp [noHarmDomain]

theorem c0_share_three_quarters_bounded (count : Nat) (hc : 1 ≤ count) :
    1 ≤ c0Keep count 3 4 ∧ c0Keep count 3 4 ≤ count := by
  simp only [c0Keep, ceilDiv]; omega

theorem c0_share_half_bounded (count : Nat) (hc : 1 ≤ count) :
    1 ≤ c0Keep count 1 2 ∧ c0Keep count 1 2 ≤ count := by
  simp only [c0Keep, ceilDiv]; omega

/-- Binomial coefficient C(n, k) for exact 2^16 sign-flip enumeration on 8+8 paired groups. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

def iabs (z : Int) : Int := if z ≥ 0 then z else -z

/-- Exact number of sign assignments out of 65,536 with signed mean >= observed mean
for 16 groups `[x, y, x, y, ...]` (8 copies of `x` and 8 copies of `y`). -/
def signFlipCount8x8 (x y : Int) : Nat := Id.run do
  let ax := iabs x
  let ay := iabs y
  let obs16 := 8 * (x + y)
  let mut hits : Nat := 0
  for j in List.range 9 do
    let cj := choose 8 j
    let sj : Int := 2 * Int.ofNat j - 8
    for k in List.range 9 do
      let sk : Int := 2 * Int.ofNat k - 8
      if sj * ax + sk * ay ≥ obs16 then
        hits := hits + cj * choose 8 k
  return hits

end RuleSpec

open RuleSpec in
/-- Answer table covering:
1. `sym8x8`: 16-group symmetric vectors `[m + h, m - h] * 8` across `se = 0` (`param = 0`),
   `d = +-0.01` (`mean_bp = +-100`), `d = +-0.02`, inside-margin and wide-interval cases.
2. `radix16`: 16-group binary-radix vectors `[+-2^15, ..., +-2^0]` scaled to `mean_bp` with
   exact sign-flip numerator `param = p_num_65536` right on the two protocol thresholds
   (`1092` vs `1093` for `0.05 / 3`, and `3276` vs `3277` for `0.05`). For every `radix16`
   vector with `mean_bp >= 101` and `1 <= p_num <= 32768`, `half_ci90 >= 0.947 * mean_bp`,
   so `ciHigh >= 1.947 * mean_bp > 100` (outside `[-0.01, +0.01]`). -/
def main : IO Unit := do
  IO.println "kind,mean_bp,param,p_num_65536,verdict,training_works_on_neg_d,no_harm"
  let means : List Int := [-300, -200, -199, -100, -85, -60, -50, 0, 40, 60, 80, 85, 99, 100, 101, 150, 199, 200, 201, 300]
  let halves : List Int := [0, 15, 40, 50, 60, 99, 100, 101, 150, 250, 400]
  for m in means do
    for half in halves do
      -- Keep exact boundary means (`m == 100`, `m == 200`, `m == -200`) at zero spread,
      -- and KEEP nonzero-spread CI boundary rows (`m + half == 100`, `m - half == -100`)
      -- so `hi <= margin` vs `hi < margin` and `lo >= -margin` vs `lo > -margin` are tested!
      let boundaryMean := m == 100 || m == 200 || m == -200
      if half == 0 || !boundaryMean then
        let mScaled : Int := m * 1000000
        let hScaled : Int := half * 2209283
        let pPos := signFlipCount8x8 (mScaled + hScaled) (mScaled - hScaled)
        let v := compareVerdict m (m - half) (m + half) pPos
        let tw := if trainingWorks (-m) pPos then "1" else "0"
        let nh := if noHarmDomain (m + half) then "1" else "0"
        IO.println s!"sym8x8,{m},{half},{pPos},{v.label},{tw},{nh}"
  let radixMeans : List Int := [99, 101, 150, 199, 201, 250]
  let radixPs : List Nat := [1, 1091, 1092, 1093, 1094, 3275, 3276, 3277, 3278, 16384]
  for m in radixMeans do
    for pNum in radixPs do
      -- For `m >= 99` and `radix16`, `ciHigh >= 192 > 100`, so `isAsGood` and `noHarm` are false
      let v := compareVerdict m 0 (2 * m) pNum
      let tw := if trainingWorks (-m) pNum then "1" else "0"
      let nh := if noHarmDomain (2 * m) then "1" else "0"
      IO.println s!"radix16,{m},{pNum},{pNum},{v.label},{tw},{nh}"
