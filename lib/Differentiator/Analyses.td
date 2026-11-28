//===--- Analyses.td - what clad's analyses look for ------*- tablegen -*-===//
//
// The one place clad's analyses are described: which analyses there are, what
// construct each one can act on, every way an input can miss that construct,
// the wording of every message they emit, and the documentation a reader gets
// sent to.
//
// To add an analysis, write one def:
//
//   def MyAnalysis : Analysis</*name=*/"mine", /*legacy=*/"mine",
//                             /*onByDefault=*/0, /*requestBit=*/13,
//                             "skips the adjoint of a value nobody reads">;
//
// and build. That is the whole of it. The def gives you
//
//   -fenable-analysis=mine / -fdisable-analysis=mine   the command line
//   -enable-mine / -disable-mine                       the older spelling
//   clad::opts::enable_mine / disable_mine             one request
//   Options::EnableMyAnalysisAnalysis                  what was asked for
//   DiffRequest::EnableMyAnalysisAnalysis              what a request carries
//   a line on -help, and a row on the reference page
//
// What it does not give you is anything that runs the analysis: that is code,
// and each analysis is different.
//
// A fallback -- what clad does where it cannot differentiate something -- is
// written the same way, with a Fallback def, and takes a pair of positions
// from the same space.
//
// The number is a position, not a value, and the only part to choose. The
// defs below are written in position order and say where the free ones start;
// put the new one there, in order. A number that is already spoken for, by an
// analysis or by an option clad::opts spells out, is an error naming what took
// it rather than a quiet collision.
//
// Five files are rendered from it, none of them committed. The three headers
// are built before anything that expands them, into the build directory:
//
//   include/clad/Differentiator/Analyses.def   the analyses
//   lib/Differentiator/AnalysisDescs.def       the constructs and their misses
//   lib/Differentiator/Diagnostics.def         the messages
//
// and the two pages where the documentation is built:
//
//   docs/userDocs/source/user/Analyses.rst     the page reports link to
//   docs/userDocs/source/user/Diagnostics.rst  the messages, as a reference
//
//===----------------------------------------------------------------------===//

// An analysis clad can run. Every one of them is optional: it may change the
// code clad generates, never the values that code computes. With all of them
// off clad must still produce a correct derivative, only a more conservative
// one.
class Analysis<string name, string legacy, bit onByDefault, int requestBit,
               string summary> {
  // How the analysis is named to users, as -fdisable-analysis takes it.
  string Name = name;
  // Suffix of two things that spell an analysis the older way: the original
  // -enable-<legacy>/-disable-<legacy> pair, which -fenable-analysis=<name>
  // has since replaced, and clad::opts::enable_<legacy>, which it has not.
  // The second is public API -- a user writes clad::opts::enable_va -- so
  // this is not free to follow Name even once the flags go.
  string Legacy = legacy;
  // Whether it runs when no switch selects it.
  bit Default = onByDefault;
  // Where clad::opts::enable_<legacy> sits in the bitmask a request carries,
  // counted from ORDER_BITS; disable_<legacy> takes the bit above it. A
  // position, not a value: the two are OR-able once shifted, these numbers
  // are not.
  //
  // They are baked into every translation unit that names one, so a number is
  // never reused and never changes. Pick any free pair from the list below
  // and clad-tblgen will tell you if it is taken, by an analysis or by one of
  // the options CladConfig.h writes out by hand -- those are the Reserved
  // entries, there so that the list is the whole space.
  int RequestBit = requestBit;
  // One line for -help.
  string Summary = summary;
}

// Something clad can do where it cannot differentiate a call: a function with
// no body, say. Unlike an analysis a fallback changes the values a derivative
// computes -- it is an approximation, or the decision not to make one -- so it
// is never folded into -fdisable-analysis=all, and is switched on its own:
//
//   -f<name> / -fno-<name>                  the command line, the last decides
//   clad::opts::enable_<opt> / disable_<opt> one request
//   Options::Enable<Id>Fallback             what was asked for
//   DiffRequest::Enable<Id>Fallback         what a request carries
//
// where <opt> is <name> with its dashes made underscores.
class Fallback<string name, bit onByDefault, int requestBit, string summary> {
  // How the command line spells it, after -f and -fno-.
  string Name = name;
  // Whether clad falls back when no switch says otherwise.
  bit Default = onByDefault;
  // Where clad::opts::enable_<opt> sits, as an analysis' RequestBit does;
  // disable_<opt> takes the bit above it.
  int RequestBit = requestBit;
  // One line for -help: what clad does when it falls back.
  string Summary = summary;
}

// A clad::opts bit that something other than an analysis has taken. These
// four are generated into the enum like the analyses are, and are here for
// the same reason: so a position is spoken for in one place, and so the check
// that hands them out can see the whole space and name what took the number
// you picked.
class Reserved<int firstBit, string name> {
  int FirstBit = firstBit;
  string Name = name;
}

// The positions, in order, so that a free one can be seen. An analysis takes
// two, the one it names and the one above it; a reserved option takes one.
// Reading order is for us -- clad-tblgen sorts by position, so a def may go
// anywhere.
def : Reserved</*firstBit=*/0, /*name=*/"use_enzyme">;
def : Reserved</*firstBit=*/1, /*name=*/"vector_mode">;
def TBR : Analysis</*name=*/"tbr", /*legacy=*/"tbr", /*onByDefault=*/1,
                   /*requestBit=*/2,
                   "skips storing a value whose reverse sweep can recover it">;
def : Reserved</*firstBit=*/4, /*name=*/"diagonal_only">;
def Varied : Analysis</*name=*/"activity", /*legacy=*/"va", /*onByDefault=*/0,
                      /*requestBit=*/5,
                      "skips the adjoint of a value no input can vary">;
// 7 was clad::immediate_mode, which clad now works out for itself.
def Liveness : Analysis</*name=*/"liveness", /*legacy=*/"liveness",
                        /*onByDefault=*/1, /*requestBit=*/7,
                        "skips forward work whose result nothing reads">;
def Useful : Analysis</*name=*/"useful", /*legacy=*/"ua", /*onByDefault=*/0,
                      /*requestBit=*/9,
                      "skips the adjoint of a value no output depends on">;
def Loop : Analysis</*name=*/"loop", /*legacy=*/"loop", /*onByDefault=*/1,
                    /*requestBit=*/11,
                    "proves what a function's counted loops allow: a trip "
                    "count the reverse sweep recomputes, and the range of a "
                    "pointer parameter the body writes">;
def NumericalDiff : Fallback</*name=*/"numerical-diff-fallback", /*onByDefault=*/1,
                             /*requestBit=*/13,
                             "approximates the callee's derivative by "
                             "central differences">;
def Access : Analysis</*name=*/"access", /*legacy=*/"access",
                      /*onByDefault=*/1, /*requestBit=*/15,
                      "records the memory each function reads and writes; "
                      "tells which calls need no saved state and which "
                      "contribute nothing">;
// 17 and up are free.

// One way an input can miss a construct. Detail says what the code does instead,
// in one short sentence about that code -- not about the analysis, which the
// reader does not have to know anything about to act on it. It is printed as
// the first note of a report and listed on the construct's documentation page.
class Miss<string detail> {
  string Detail = detail;
}

def IndexNotCounted : Miss<"no counted loop steps the index of this write">;
def IndexNotUnderstood : Miss<"the index is neither a constant nor a variable">;
def WritesDisagree : Miss<"two writes here cover ranges that are not one range">;
def BoundNotUsable : Miss<"the bound is neither a parameter nor a constant, so "
                          "a caller cannot work it out">;
def OpaqueWrite : Miss<"this writes through a pointer that cannot be traced "
                       "back to a parameter">;
def NoDefinition : Miss<"this function has no body in this file">;

def CondNotComparison : Miss<"the condition is not a comparison">;
def CondNotBelow : Miss<"the comparison is not < or <=">;
def IndexNotVariable : Miss<"the left side of the comparison is not a variable">;
def IndexNotInteger : Miss<"the index is not an integer">;
def NoStart : Miss<"the header gives the index no start value">;
def StepNotOne : Miss<"the increment does not step the index by one">;
def FunctionReturnsEarly : Miss<"the function can return before reaching this "
                                "loop">;
def BodyExitsEarly : Miss<"the body can leave the loop early">;
def BodyMovesIndex : Miss<"the body assigns the index too">;
def StartNotStable : Miss<"the start value is written elsewhere in the "
                          "function">;
def BoundNotStable : Miss<"the bound is written elsewhere in the function">;
def CountNotLiteral : Miss<"the start or the bound is not a literal, so the "
                           "count is not known until run time">;

def ElementIsNotANumber : Miss<"one element of this is not a number, and a "
                               "register holds no more than one">;
def SubscriptsDiffer : Miss<"this is read at more than one index in the loop">;
def ArrayIsWritten : Miss<"the loop writes this too">;
def ArrayIsLocal : Miss<"this is declared inside the loop, so each iteration "
                        "gets a fresh one and its adjoint starts again">;
def ArrayEscapes : Miss<"this is used somewhere other than as the base of a "
                        "subscript, so something else may reach its adjoint">;
def IndexIsWritten : Miss<"the index reads a variable the loop writes, so it "
                          "is not the same element every iteration">;

def CalleeHasNoBody : Miss<"this function has no body in this file, so there "
                           "is nothing to read to find out which arguments it "
                           "reads">;

def CustomPullbackHasNoBody : Miss<"its custom pullback has no body in this "
                                   "file, so what it reads of the arguments is "
                                   "not known">;
def CustomPullbackNotMatched : Miss<"its custom pullback is declared, but "
                                    "not for the parameters of this callee, "
                                    "so what it reads is not known">;
def CustomPullbackCallsUnseen : Miss<"its custom pullback calls a function "
                                     "clad cannot see into, so what it reads "
                                     "of the arguments is not known">;
def CalleeIsMethod : Miss<"clad does not yet work out what the pullback of a "
                          "method reads">;
def ConstructorTakesReference : Miss<"the constructor takes this argument by "
                                     "non-const reference, which clad does "
                                     "not yet look into, so it saves it">;
def CalleeOnCallCycle : Miss<"the callee calls back into a function whose "
                             "pullback is being worked out, so what its own "
                             "pullback reads is not known">;
def ReadNotPlaced : Miss<"clad cannot tell which memory this reads">;
def CallReadNotPlaced : Miss<"clad cannot tell which memory an argument of "
                             "this call refers to, which the callee reads">;
def CallWriteNotPlaced : Miss<"clad cannot tell which memory an argument of "
                              "this call refers to, which the callee writes">;
def CalleeHidesFromTBR : Miss<"the callee passes a lambda with control flow "
                              "of its own to a function, which the "
                              "to-be-recorded analysis does not look into, "
                              "so what its pullback reads is not known">;
def UnreadCalleeHasNoBody : Miss<"the callee has no body in this file, so "
                                 "what else it changes is not known">;
def CalleeWritesGlobal : Miss<"the callee, or a function it calls, writes a "
                              "global">;
def CalleeCallsIndirectly : Miss<"the callee, or a function it calls, calls "
                                 "through a pointer or a virtual function, so "
                                 "what it writes is not known">;
def CallWritesUnknown : Miss<"this call writes through a pointer whose target "
                             "is not known, such as one an object holds">;
def CalleeWritesUnknown : Miss<"the callee, or a function it calls, writes "
                               "through a pointer whose target is not known">;
def OutputNotRestrict : Miss<"the pointer parameter is not __restrict, so "
                              "another one may read what this writes">;
def OutputStoreHasEffects : Miss<"the value stored, or its index, calls a "
                                  "function or has a side effect">;
def OutputFunctionUnplaced : Miss<"the function reaches memory clad cannot "
                                   "tell apart, or calls itself">;
def VariedUnplaced : Miss<"it may be memory clad cannot tell apart from what "
                           "varies">;
def VariedWrittenByCallee : Miss<"it is handed to a function that may write "
                                  "through it, which clad takes to make it "
                                  "vary">;
def VariedNoParameter : Miss<"it is passed where the callee has no parameter "
                              "clad can look at, so clad takes it to vary">;
def VariedMemberObject : Miss<"it is the object of a member call, whose "
                               "adjoint the call works with">;
def VariedConstructorArgument : Miss<"a constructor takes it by pointer or "
                                      "reference, which clad takes to make it "
                                      "vary">;
def UsefulLocalAlias : Miss<"it is a local reference or pointer that may be "
                             "written through, which clad takes to reach an "
                             "output">;
def UsefulRangeFor : Miss<"it is one of the variables of a range for, which "
                           "clad differentiates together">;
def NotACall : Miss<"this is not a call, and clad leaves out of the forward "
                     "sweep only calls so far">;
def RecomputeNotNumber : Miss<"it is not a number: clad computes again only "
                               "numbers so far">;
def RecomputeWritesMemory : Miss<"the function writes memory other than its own "
                                  "variables, so this could load a different "
                                  "value in the reverse sweep">;
def RecomputeLoopNotCounted : Miss<"the loop around it is not a counted "
                                    "loop whose bounds stay put, so clad "
                                    "cannot tell which iterations ran it">;
def RecomputeNotInLoopBody : Miss<"it is not declared directly in the body "
                                   "of the loop around it, so not every "
                                   "iteration runs it">;
def RecomputeRewritten : Miss<"it is written again after its declaration">;
def RecomputeInitNotSimple : Miss<"its initializer is not a few operations on "
                                  "parameters nothing writes and on loop "
                                  "indices">;
def RecomputeAdjointPointer : Miss<"it is the adjoint of a pointer, which clad "
                                   "keeps on a tape">;
def CalleeCallsBodiless : Miss<"the callee, or a function it calls, calls a "
                               "function with no body in this file, so what "
                               "else it does is not known">;

// One message clad emits. The wording is user-facing: worth reviewing on its
// own, worth quoting in the documentation without drifting, and worth finding
// when someone asks what clad says about a subject. Text takes clang's %0
// placeholders, filled in at the site that emits it.
//
// Only the messages the analyses emit are here so far. The rest are still
// literals at their sites and move over as they are touched. A message gets
// no code when it moves: a CLAD number is the anchor of a documentation
// section, and it is the construct that has one to send a reader to, not the
// sentence announcing it. Clang numbers none of its own diagnostics either.
class Diagnostic<string severity, string text> {
  // Remark, Note, Warning or Error, spelled as clang::DiagnosticsEngine does.
  string Severity = severity;
  string Text = text;
}

// What an analysis left in the derivative, and why.
def remark_construct_cost : Diagnostic<"Remark", "%0">;
def remark_construct_cost_for : Diagnostic<"Remark", "'%0': %1">;
def note_construct_miss : Diagnostic<"Note", "%0">;
def note_construct_fix :
    Diagnostic<"Note", "to avoid this, make it %0 (CLAD%1)">;
def note_analysis_off :
    Diagnostic<"Note", "the %0 analysis is off (-fdisable-analysis=%0)">;
// An analysis that did not run on a derivative it could have acted on.
def remark_analysis_not_run :
    Diagnostic<"Remark", "the %0 analysis did not run on this derivative">;
def note_analysis_off_by_default :
    Diagnostic<"Note", "it is off unless asked for (-fenable-analysis=%0)">;
def note_analysis_not_nested :
    Diagnostic<"Note", "clad does not yet run it on a derivative it plans "
                       "after it generates the function it differentiates">;
def note_analysis_no_body :
    Diagnostic<"Note", "clad planned this derivative before it generated the "
                       "body of the function it differentiates">;

// A value the reverse sweep cannot recompute, so the forward sweep stores it.
def remark_value_kept :
    Diagnostic<"Remark", "clad keeps this value for the reverse sweep">;
def note_tbr_could_not_prove :
    Diagnostic<"Note", "to-be-recorded analysis could not show it unused">;
def note_tbr_disabled :
    Diagnostic<"Note", "to-be-recorded analysis is disabled">;
def err_analysis_unexplained :
    Diagnostic<"Error", "the %0 analysis keeps this for no reason it can "
                        "name (-fcheck-analysis-reasons)">;
def note_derivative_requested :
    Diagnostic<"Note", "in the derivative of '%0' requested here">;
def note_kept_value_is :
    Diagnostic<"Note", "the value kept is the one this expression had">;

// Where a hand-written derivative would do much less work (-Rclad-perf).
def remark_perf_replay :
    Diagnostic<"Remark", "the pullback of %0 runs its forward work again, about "
                         "%1%% of the work of the gradient of %2">;
def note_perf_replayed : Diagnostic<"Note", "it runs %0 again">;
def note_perf_replayed_body :
    Diagnostic<"Note", "it runs the loops and arithmetic of its own body again">;
def note_perf_split :
    Diagnostic<"Note", "a hand-written '%0_reverse_forw' that hands its "
                       "pullback what it needs through clad::pullback_state "
                       "runs it once">;
def remark_perf_structure :
    Diagnostic<"Remark", "%0 is constant except %1 of its %2 entries, which its "
                         "derivative treats as all varying, about %3%% of the "
                         "work of the gradient of %4">;
def note_perf_structure :
    Diagnostic<"Note", "a hand-written pullback of %0 that touches only those "
                       "entries skips the rest">;

// A call to a function clad cannot differentiate, and what it does instead.
def warn_undefined_function :
    Diagnostic<"Warning", "attempted differentiation of function %0 without "
                          "definition and no suitable overload was found in "
                          "namespace 'custom_derivatives'">;
def note_numdiff_not_viable :
    Diagnostic<"Note", "numerical differentiation is not viable for %0; "
                       "considering %0 as 0">;
def note_numdiff_fallback :
    Diagnostic<"Note", "falling back to numerical differentiation for %0 "
                       "since no suitable overload was found and clad could "
                       "not derive it; -fno-numerical-diff-fallback turns this off">;
def note_numdiff_off :
    Diagnostic<"Note", "the numerical-diff fallback is off for this request; "
                       "considering %0 as 0">;
// Two requests for one derivative that disagree on a fallback. Clad names a
// derivative after the function and the mode alone, so it cannot generate
// both -- and a function reached from several requests, a helper they share,
// gets one derivative that all of them use.
def err_fallback_conflict :
    Diagnostic<"Error", "the derivative of %0 is already generated with %1 "
                        "%select{off|on}2; every request that reaches %0 "
                        "uses that one derivative, so they have to ask for "
                        "the fallback the same way">;
// The macro that used to turn the numerical-diff fallback off. Ignored, it
// would turn it back on without a word.
def err_no_num_diff_macro :
    Diagnostic<"Error", "CLAD_NO_NUM_DIFF no longer turns the numerical-diff "
                        "fallback off; pass -fno-numerical-diff-fallback to clad "
                        "instead (-Xclang -plugin-arg-clad -Xclang "
                        "-fno-numerical-diff-fallback)">;

// A construct an analysis can act on.
class Desc<Analysis analysis, int number, string name, string cost> {
  // Which analysis acts on it.
  Analysis Owner = analysis;
  // The number a report prints for it, as CLAD1001 and up, and the anchor of
  // its section in the generated documentation. A code is never reused and never
  // changes: it is what a reader searches for and what a build log keeps.
  int Code = number;
  // How the construct is named to users, article included: a report reads it as
  // "make it <Name>".
  string Name = name;
  // What clad emits where the construct is missed, in the code's terms: the extra
  // work the reader is paying for. It is the report's first line.
  string Cost = cost;
  // Every way an input can miss it, in the order the page lists them.
  list<Miss> Misses = [];
  // The section of the documentation about it, in reStructuredText. What to
  // write for the construct, and why clad wants it, belong here, where there is
  // room for an example; a diagnostic has none. The ways to miss it are
  // appended to this from Misses.
  string Doc = "";
}

def CountedLoop : Desc<Loop, 1001, "a counted loop",
                        "clad adds a counter to this loop and increments it "
                        "every iteration"> {
  let Misses = [CondNotComparison, CondNotBelow, IndexNotVariable,
                IndexNotInteger, NoStart, StepNotOne, FunctionReturnsEarly,
                BodyExitsEarly, BodyMovesIndex, StartNotStable, BoundNotStable];
  let Doc = [{
An integer index stepped by one, from a start up to a bound, where nothing
else in the function writes the start, the bound or the index::

  for (int i = 0; i < n; i++)     // counted, as long as the body leaves n and i alone
    s += x[i] * y[i];

The reverse sweep of a loop has to run as many times as the loop did. For a
counted loop clad works that number out from the bounds, so the forward
sweep carries nothing. Otherwise it adds a counter, increments it every
iteration, and for a nested loop pushes each count onto a tape, which
allocates::

  int k = n;
  for (int i = 0; i < k; i++) {   // not counted: the body writes k
    s += x[i];
    k = k - 1;
  }

Rewriting the second loop to run to a bound nothing else touches is what
makes the counter go away.
}];
}

def BroadcastRead : Desc<Loop, 1002, "a broadcast read",
                          "clad adds to this adjoint in memory on every "
                          "iteration, which keeps the loop from vectorising"> {
  let Misses = [ElementIsNotANumber, SubscriptsDiffer, ArrayIsWritten,
                ArrayIsLocal, ArrayEscapes, IndexIsWritten];
  let Doc = [{
An element read on every iteration at an index the loop never moves, and
read nowhere else in the loop::

  for (int j = 0; j < n; j++)
    s += x[i] * w[j];             // x[i] is a broadcast read of the j loop

The adjoint of a broadcast read is a sum over the loop. Clad keeps that sum
in a register and adds it to memory once after the loop. Accumulated in
place instead, it is a store to an address that does not change, and that
one store is what stops the loop vectorising: LLVM reports it as a *write to
a loop invariant address*::

  for (int j = 0; j < n; j++)
    s += x[0] * x[j];             // x is read at two indices, so neither moves

A read the loop's own index moves is not a broadcast read at all, and clad
says nothing about it.
}];
}

def BoundedWrite : Desc<Loop, 1003, "a bounded write",
                         "clad watches every address written here instead of "
                         "copying one range"> {
  let Misses = [IndexNotCounted, IndexNotUnderstood, WritesDisagree,
                BoundNotUsable, OpaqueWrite, NoDefinition];
  let Doc = [{
A write through a pointer parameter whose range clad can express in that
function's own parameters::

  void subtract(int d, const double* x, const double* y, double* out) {
    for (int i = 0; i < d; i++)
      out[i] = x[i] - y[i];       // out is written over [0, d)
  }

A call site that knows the range copies it once before the call and restores
it after. Without it, clad falls back to watching every address the callee
writes, which costs a record per element and a scan per restore.

The range has to be one range, over an index some counted loop steps, up to
a bound the caller can work out: another parameter, or a constant.
}];
}

def ArrayRecord : Desc<Loop, 1005, "a loop with a literal count",
                        "clad pushes what this loop stores onto a tape and "
                        "pops it back, instead of keeping it in an array "
                        "indexed by the loop"> {
  let Misses = [CountNotLiteral];
  let Doc = [{
A counted loop whose start and bound are both literals::

  for (int i = 0; i < 15; i++)    // fifteen iterations, known while compiling
    t = f(x, i);                   // t's fifteen values live in an array

What the body stores for the reverse sweep, one value per iteration, takes
a slot in an array of that many at the loop's index, and the reverse sweep
reads it back by the same index, rather than pushing it onto a tape and
popping it. The optimiser then sees an array where it saw calls into a
tape. A loop clad cannot count, or one whose count is known only at run
time, keeps the tape.
}];
}

def TransparentCall : Desc<TBR, 1004, "a call clad can look inside",
                            "clad saves every argument of this call for the "
                            "reverse sweep"> {
  let Misses = [CalleeHasNoBody, CustomPullbackHasNoBody,
                CustomPullbackNotMatched, CustomPullbackCallsUnseen,
                CalleeIsMethod, CalleeOnCallCycle, CalleeHidesFromTBR,
                ConstructorTakesReference];
  let Doc = [{
A direct call to a function with a body in this file.

The to-be-recorded analysis decides which values the reverse sweep will read
back, so that the forward sweep saves only those. At a call it needs to know
which arguments the callee reads and which it writes, and it learns that by
analysing the callee. Where it cannot, every argument is saved.

Moving the definition into a header, or calling the function directly rather
than through a pointer, is what lets the analysis see it.

A callee with a custom pullback reads what that pullback's body reads, so the
pullback's body has to be visible too, and see into what it calls. In code
clad generates, such as the pushforward a second derivative differentiates
again, the analysis works out each callee's pullback when it meets the call;
it does not do that yet for a method, or for a callee that calls back into a
function being worked out.
}];
}

def RecomputedValue : Desc<Loop, 1007,
                           "a value the reverse sweep computes again",
                           "clad keeps this value on a tape at every "
                           "iteration, instead of computing it again in the "
                           "reverse sweep"> {
  let Misses = [RecomputeNotNumber, RecomputeWritesMemory, RecomputeRewritten,
                RecomputeInitNotSimple, RecomputeAdjointPointer,
                RecomputeLoopNotCounted, RecomputeNotInLoopBody];
  let Doc = [{
A local declared directly in the body of a counted loop, whose initializer is
a few operations on parameters nothing writes and on the loop's indices::

  for (int i = 0; i < n; i++) {
    double xi = 2 * x[i];
    y += xi * xi;
  }

The reverse sweep needs xi at every iteration. Rather than keep each one on a
tape, clad computes it again where the reverse sweep enters the iteration:
the values it reads are the same there. It does so for numbers, in a
function that writes only its own variables, for a local nothing writes after
its declaration.
}];
}

def PlacedAccess : Desc<TBR, 1008, "an access to memory clad can tell apart",
                       "clad keeps values for the reverse sweep that this "
                       "may read or write"> {
  let Misses = [ReadNotPlaced, CallReadNotPlaced, CallWriteNotPlaced];
  let Doc = [{
A read or a call argument whose memory the access layer can name: a variable,
an element of an array or of a container clad knows, or what a parameter
points to.

The to-be-recorded analysis keeps a value for the reverse sweep only where a
read the reverse sweep needs may see it. A read of memory it cannot name may
see any value, so every write it could reach keeps the value it overwrites,
and a call that may write memory it cannot name keeps the values of
everything it may reach. The remark points at that read or argument.

Naming the memory directly, as an element of a std::vector or an array rather
than through a pointer a function returns, is what lets the analysis tell it
apart.
}];
}

def UnreadOutput : Desc<Liveness, 1009,
                       "a store into an output nothing reads",
                       "clad keeps this store in the forward sweep of the "
                       "pullback, although nothing reads what it writes"> {
  let Misses = [OutputNotRestrict, OutputStoreHasEffects,
                OutputFunctionUnplaced];
  let Doc = [{
``p[i] = e`` or ``*p = e`` in a pullback, into a pointer parameter whose
callers read nothing it writes before the pullback writes it again.

The pullback runs the function forward from its caller's values before its
reverse sweep. A store into an output parameter that nothing reads after it,
neither later in the function nor in the caller, is left out of that forward
run. Liveness can show that only where the parameter is ``__restrict``, so
that no other pointer reads it, where the value and its index call nothing and
change nothing else, and where it can tell apart all the memory the function
reaches. The remark names which of these it missed for a store that would be
left out otherwise.
}];
}

def NoVariedInput : Desc<Varied, 1010, "a value no input varies",
                        "clad keeps the adjoint of this, although it may not "
                        "vary with any input"> {
  let Misses = [VariedUnplaced, VariedWrittenByCallee, VariedNoParameter,
                VariedMemberObject, VariedConstructorArgument];
  let Doc = [{
A variable whose value does not depend on any input the derivative is taken
with respect to.

The activity analysis (-fenable-analysis=activity) leaves out the adjoint of
such a variable and every statement that only updates it. It follows what
varies through the function's reads and writes, and takes a variable to vary
where it cannot follow: memory it cannot tell apart from varied memory, an
argument a callee may write through, the object of a member call, and an
argument a constructor takes by pointer or reference. The remark names which
of these it took the variable to vary for.
}];
}

def NoUsefulOutput : Desc<Useful, 1011, "a value no output uses",
                         "clad keeps the tangent of this, although no output "
                         "may depend on it"> {
  let Misses = [UsefulLocalAlias, UsefulRangeFor];
  let Doc = [{
A variable nothing the function returns or writes for its caller depends on.

The useful analysis (-fenable-analysis=useful) leaves out the tangent of such
a variable in forward mode. It follows what reaches an output through the
function's reads and writes, and takes a variable to reach one where it cannot
follow: a local reference or pointer that may be written through, and the
variables of a range for, which forward mode differentiates together. The
remark names which.
}];
}

def UnreadCall : Desc<Liveness, 1006, "a call whose results nothing reads",
                      "clad runs this in the forward sweep, although "
                      "nothing reads what it computes there"> {
  let Misses = [UnreadCalleeHasNoBody, CallWritesUnknown, CalleeWritesGlobal,
                CalleeWritesUnknown, CalleeCallsIndirectly,
                CalleeCallsBodiless, NotACall];
  let Doc = [{
A call, as a statement of its own, whose writes nothing reads::

  void twice(State& s, double k) {
    step(s, k);
    step(s, k);   // nothing reads s after this call
  }

  double cost(double x) {
    double err;
    objective(x, &err);   // only the return reads err
    return err;
  }

In a gradient or a pullback, ``return err;`` does not count as a read: the
derivative does not return the value.

The reverse sweep puts back what such a call changed before it runs the
call's pullback, and the pullback works out again whatever it needs. So the
forward sweep has no reason to run the call: clad leaves it out.

Clad has to be sure nothing else sees the call's effects. It follows
pointers and references to what the call writes, and keeps the call when a
later statement, the function's caller or a lambda capturing it by reference
may read that. It also keeps a call that may do what clad cannot see: one
that, itself or through a function it calls, writes a global, writes through
a pointer whose target is not known, calls through a pointer or a virtual
function, or calls a function with no body in this file other than a builtin
without side effects, such as sqrt.
}];
}

// What is generated, and in which order.
def Clad {
  list<Desc> Descs = [CountedLoop, BroadcastRead, BoundedWrite,
                      TransparentCall, ArrayRecord, UnreadCall,
                      RecomputedValue, PlacedAccess, UnreadOutput,
                      NoVariedInput, NoUsefulOutput];
  list<Diagnostic> Diagnostics = [remark_construct_cost,
                                  remark_construct_cost_for,
                                  note_construct_miss, note_construct_fix,
                                  note_analysis_off, remark_analysis_not_run,
                                  note_analysis_off_by_default,
                                  note_analysis_not_nested,
                                  note_analysis_no_body, remark_value_kept,
                                  note_tbr_could_not_prove, note_tbr_disabled,
                                  err_analysis_unexplained,
                                  note_derivative_requested,
                                  note_kept_value_is, remark_perf_replay,
                                  note_perf_replayed, note_perf_replayed_body,
                                  note_perf_split,
                                  remark_perf_structure, note_perf_structure,
                                  warn_undefined_function,
                                  note_numdiff_not_viable,
                                  note_numdiff_fallback, note_numdiff_off,
                                  err_fallback_conflict,
                                  err_no_num_diff_macro];
  string Title = "What the analyses look for";
  string Overview = [{
Clad generates a correct derivative for any code it can differentiate. How
fast that derivative is depends on what its analyses can prove about the
code, and each analysis proves it by recognising a *construct*: a pattern it
knows how to exploit. Code that fits a construct gets the cheaper derivative.
Code that does not still gets a correct one, built the conservative way.

This page lists the constructs, what each one buys, and what clad emits instead
when your code misses it. Each construct has a code, ``CLAD1001`` and up, which
its reports print and which never changes; one section here per code.

Seeing what clad declined
=========================

Ask an analysis to report what it looked for and did not find::

  clang -fplugin=clad.so -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=loop ...

The name is that of an analysis listed under *Turning an analysis on or off*
below, the same names ``-fdisable-analysis=`` takes. Each report reads the same
way: what clad had to emit, what in the code forced it, and what to write
instead.

.. code-block:: none

  gmm.cpp:53:3: remark: clad adds a counter to this loop and increments it every iteration
  gmm.cpp:53:23: note: the bound is written elsewhere in the function
  gmm.cpp:53:3: note: to avoid this, make it a counted loop (CLAD1001)

The caret of the first note is on what caused it, which is not always where
the cost lands. Above, the cost is the loop; the cause is its bound.

An analysis that cannot show something unneeded keeps it, and says why with
one of the constructs below. ``-fcheck-analysis-reasons`` checks that it can:
each thing an analysis keeps with no reason it can name is an error, at what it
keeps. Such an error is a gap in what these reports cover, and so a bug in
clad, not in your code.

To check whether an analysis is behind a wrong derivative, turn it off with
``-fdisable-analysis=<name>``, or turn off all of them with
``-fdisable-analysis=all``. Every analysis is optional by construction: with
all of them off clad still computes the same values, only more slowly. If a
derivative changes when you disable one, that is a bug in clad, and a good
bug report.
}];
}
