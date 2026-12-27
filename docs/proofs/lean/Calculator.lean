import RepyabilityProofs.Calculate

/-!
# The calculator, as a program

It reads one diagram a line and prints one line for each:

    bits | m m ... | k pred ... ; name part k pred ... ; name part k pred ... ; ...

All are whole numbers. Part `i` works with chance `m / 2 ^ bits`, `m` the `i`-th of the second
field. The third field has the output first (its `k` and its predecessors) and then the vertices
in a topological order (name, part, `k` and predecessors). The predecessor `i` is the input.

It prints `R Q`, in hexadecimal: the reliability is `R / 2 ^ (bits * parts)` and the unreliability
`Q / 2 ^ (bits * parts)`, where `parts` is how many different parts the vertices stand for. A line
that it does not accept gives `refused` and why.

What it runs is `calculate`, on whole numbers, once `isOrdered` has accepted the order:
`calculate_eq` and `topological_of_isOrdered` say that the answer is right.
-/

open Repyability

/-- States in the order of their numbers, one after another. -/
def before (a b : Counted ℕ) : Bool :=
  match compare a.1 b.1 with
  | .lt => true
  | .gt => false
  | .eq => (compare a.2 b.2).isLE

def words (s : String) : List String := (s.splitOn " ").filter (· ≠ "")

def number (s : String) : Except String ℕ :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"not a number: {s}"

def source (s : String) : Except String (Source ℕ) :=
  if s = "i" then .ok .input else .vertex <$> number s

/-- One vertex as read. -/
structure Line where
  name : ℕ
  part : ℕ
  k : ℕ
  pred : List (Source ℕ)
  deriving Inhabited

def vertexLine (s : String) : Except String Line :=
  match words s with
  | name :: part :: k :: pred => do
    return { name := ← number name, part := ← number part, k := ← number k,
             pred := ← pred.mapM source }
  | _ => .error s!"not a vertex: {s}"

/-- The answer to one line. -/
def answer (line : String) : Except String String := do
  let [bits, weights, graph] := line.splitOn "|" | .error "not three fields"
  let [bits] := words bits | .error "not one number of bits"
  let bits ← number bits
  let one := 2 ^ bits
  let weights := (← (words weights).mapM number).toArray
  let output :: rest := graph.splitOn ";" | .error "no output"
  let k :: pred := words output | .error "no k for the output"
  let k ← number k
  let pred ← pred.mapM source
  let lines ← rest.mapM vertexLine
  let size := lines.foldl (fun n v => max n (v.name + 1)) 0
  let table := lines.foldl (fun t v => t.set! v.name v) (Array.replicate size default)
  let sets := table.map fun v => v.pred.toFinset
  let out := pred.toFinset
  let D : Diagram ℕ ℕ :=
    { vertices := (lines.map (·.name)).toFinset
      pred := fun | .output => out | .vertex v => sets.getD v ∅
      k := fun | .output => k | .vertex v => (table.getD v default).k
      part := fun v => (table.getD v default).part }
  let order := lines.map (·.name)
  if lines.any fun v => weights.size ≤ v.part then .error "a part without a chance"
  if weights.any fun m => one < m then .error "a chance above 1"
  if !isOrdered D order then .error "the order is not topological"
  let (works, fails) :=
    calculate D (fun i => weights.getD i 0) (fun i => one - weights.getD i 0) before order
  return s!"{String.ofList (Nat.toDigits 16 works)} {String.ofList (Nat.toDigits 16 fails)}"

def main : IO Unit := do
  let input ← IO.getStdin
  let output ← IO.getStdout
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    if (words line.trimAscii.toString) = [] then continue
    match answer line.trimAscii.toString with
    | .ok s => output.putStrLn s
    | .error e => output.putStrLn s!"refused: {e}"
    output.flush
