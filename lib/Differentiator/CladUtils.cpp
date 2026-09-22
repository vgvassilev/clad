#include "clad/Differentiator/CladUtils.h"

#include "clad/Differentiator/Compatibility.h"

#include "ConstantFolder.h"
#include "Diagnostics.h"

#include "clang/AST/APValue.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclAccessPair.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/TemplateName.h"
#include "clang/AST/Type.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"
#include "clang/Basic/Builtins.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/PartialDiagnostic.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Sema/Initialization.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Overload.h"
#include "clang/Sema/Ownership.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/TemplateDeduction.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include <algorithm>
#include <memory>
#include <set>
#include <vector>

using namespace clang;
namespace clad {
  namespace utils {

  clang::Sema::SemaDiagnosticBuilder diag(clang::Sema& S, CladDiag D,
                                          clang::SourceLocation Loc) {
    unsigned ID =
        S.Diags.getDiagnosticIDs()->getCustomDiagID(severityOf(D), textOf(D));
    return S.Diag(Loc, ID);
  }
  const Stmt* SkipLikelihoodHints(const Stmt* S) {
    while (const auto* AS = dyn_cast<AttributedStmt>(S)) {
      for (const Attr* A : AS->getAttrs())
        if (!isa<LikelyAttr, UnlikelyAttr>(A))
          return S;
      S = AS->getSubStmt();
    }
    return S;
  }

  void SplitCommaStmt(const Stmt* S,
                      llvm::SmallVectorImpl<const Stmt*>& Parts) {
    const auto* E = dyn_cast<Expr>(SkipLikelihoodHints(S));
    const auto* BO = E ? dyn_cast<BinaryOperator>(E->IgnoreParens()) : nullptr;
    if (!BO || BO->getOpcode() != BO_Comma) {
      Parts.push_back(S);
      return;
    }
    SplitCommaStmt(BO->getLHS(), Parts);
    SplitCommaStmt(BO->getRHS(), Parts);
  }

    static SourceLocation noLoc{};

    std::string ComputeEffectiveFnName(const FunctionDecl* FD) {
      switch (FD->getOverloadedOperator()) {
      case OverloadedOperatorKind::OO_Plus:
        return "operator_plus";
      case OverloadedOperatorKind::OO_Minus:
        return "operator_minus";
      case OverloadedOperatorKind::OO_Star:
        return "operator_star";
      case OverloadedOperatorKind::OO_Slash:
        return "operator_slash";
      case OverloadedOperatorKind::OO_Percent:
        return "operator_percent";
      case OverloadedOperatorKind::OO_Caret:
        return "operator_caret";
      case OverloadedOperatorKind::OO_Amp:
        return "operator_amp";
      case OverloadedOperatorKind::OO_Pipe:
        return "operator_pipe";
      case OverloadedOperatorKind::OO_Tilde:
        return "operator_tilde";
      case OverloadedOperatorKind::OO_Exclaim:
        return "operator_exclaim";
      case OverloadedOperatorKind::OO_Equal:
        return "operator_equal";
      case OverloadedOperatorKind::OO_Less:
        return "operator_less";
      case OverloadedOperatorKind::OO_Greater:
        return "operator_greater";
      case OverloadedOperatorKind::OO_PlusEqual:
        return "operator_plus_equal";
      case OverloadedOperatorKind::OO_MinusEqual:
        return "operator_minus_equal";
      case OverloadedOperatorKind::OO_StarEqual:
        return "operator_star_equal";
      case OverloadedOperatorKind::OO_SlashEqual:
        return "operator_slash_equal";
      case OverloadedOperatorKind::OO_PercentEqual:
        return "operator_percent_equal";
      case OverloadedOperatorKind::OO_CaretEqual:
        return "operator_caret_equal";
      case OverloadedOperatorKind::OO_AmpEqual:
        return "operator_amp_equal";
      case OverloadedOperatorKind::OO_PipeEqual:
        return "operator_pipe_equal";
      case OverloadedOperatorKind::OO_LessLess:
        return "operator_less_less";
      case OverloadedOperatorKind::OO_GreaterGreater:
        return "operator_greater_greater";
      case OverloadedOperatorKind::OO_GreaterGreaterEqual:
        return "operator_greater_greater_equal";
      case OverloadedOperatorKind::OO_LessLessEqual:
        return "operator_less_less_equal";
      case OverloadedOperatorKind::OO_EqualEqual:
        return "operator_equal_equal";
      case OverloadedOperatorKind::OO_ExclaimEqual:
        return "operator_exclaim_equal";
      case OverloadedOperatorKind::OO_LessEqual:
        return "operator_less_equal";
      case OverloadedOperatorKind::OO_GreaterEqual:
        return "operator_greater_equal";
      case OverloadedOperatorKind::OO_Spaceship:
        return "operator_spaceship";
      case OverloadedOperatorKind::OO_AmpAmp:
        return "operator_AmpAmp";
      case OverloadedOperatorKind::OO_PipePipe:
        return "operator_pipe_pipe";
      case OverloadedOperatorKind::OO_PlusPlus:
        return "operator_plus_plus";
      case OverloadedOperatorKind::OO_MinusMinus:
        return "operator_minus_minus";
      case OverloadedOperatorKind::OO_Comma:
        return "operator_comma";
      case OverloadedOperatorKind::OO_ArrowStar:
        return "operator_arrow_star";
      case OverloadedOperatorKind::OO_Arrow:
        return "operator_arrow";
      case OverloadedOperatorKind::OO_Call:
        return "operator_call";
      case OverloadedOperatorKind::OO_Subscript:
        return "operator_subscript";
      default:
        if (isa<CXXConstructorDecl>(FD))
          return "constructor";
        if (isa<CXXConversionDecl>(FD))
          return "conversion_operator";
        return FD->getNameAsString();
      }
    }

    Stmt* unwrapIfSingleStmt(Stmt* S) {
      if (!S)
        return nullptr;
      if (!isa<CompoundStmt>(S))
        return S;
      auto* CS = cast<CompoundStmt>(S);
      if (CS->size() == 0)
        return nullptr;
      if (CS->size() == 1)
        return CS->body_front();
      return CS;
    }

    bool hasNoopDerivativeAttribute(const clang::FunctionDecl* FD) {
      FD = FD->getCanonicalDecl();
      if (const FunctionDecl* TIP = FD->getTemplateInstantiationPattern())
        FD = TIP;
      for (const auto* A :
           FD->getMostRecentDecl()->specific_attrs<clang::AnnotateAttr>())
        if (A->getAnnotation() == "noop_derivative")
          return true;
      return false;
    }

    bool isNoopDerivative(const clang::FunctionDecl* FD) {
      if (hasNoopDerivativeAttribute(FD))
        return true;
      FD = FD->getCanonicalDecl();
      if (const FunctionDecl* TIP = FD->getTemplateInstantiationPattern())
        FD = TIP;
      // A derivative without a body is defined elsewhere, e.g. in another
      // translation unit, and has to be called.
      Stmt* Body = FD->getBody();
      return Body && utils::unwrapIfSingleStmt(Body) == nullptr;
    }

    CompoundStmt* PrependAndCreateCompoundStmt(ASTContext& C, Stmt* initial,
                                               Stmt* S) {
      llvm::SmallVector<Stmt*, 16> block;
      block.push_back(S);
      auto* CS = llvm::dyn_cast_or_null<CompoundStmt>(initial);
      if (CS)
        block.append(CS->body_begin(), CS->body_end());
      else if (initial)
        block.push_back(initial);
      auto stmtsRef = clad_compat::makeArrayRef(block.begin(), block.end());
      return clad_compat::CompoundStmt_Create(C, stmtsRef /**/CLAD_COMPAT_CLANG15_CompoundStmt_Create_ExtraParam1(CS), noLoc, noLoc);
    }

    CompoundStmt* AppendAndCreateCompoundStmt(ASTContext& C, Stmt* initial,
                                              Stmt* S) {
      llvm::SmallVector<Stmt*, 16> block;
      assert(isa<CompoundStmt>(initial) &&
             "initial should be of type `clang::CompoundStmt`");
      CompoundStmt* CS = dyn_cast<CompoundStmt>(initial);
      if (CS)
        block.append(CS->body_begin(), CS->body_end());
      block.push_back(S);
      auto stmtsRef = clad_compat::makeArrayRef(block.begin(), block.end());
      return clad_compat::CompoundStmt_Create(C, stmtsRef /**/ CLAD_COMPAT_CLANG15_CompoundStmt_Create_ExtraParam1(CS), noLoc, noLoc);
    }

    void BuildNNS(clang::Sema& semaRef, DeclContext* DC, CXXScopeSpec& CSS,
                  bool addGlobalNS) {
      assert(DC && "Must provide a non null DeclContext");

      // parent name specifier should be added first
      if (DC->getParent())
        BuildNNS(semaRef, DC->getParent(), CSS);

      ASTContext& C = semaRef.getASTContext();

      if (auto ND = dyn_cast<NamespaceDecl>(DC)) {
        if (!ND->isInline())
          CSS.Extend(C, ND, /*NamespaceLoc=*/utils::GetValidSLoc(semaRef),
                     /*ColonColonLoc=*/utils::GetValidSLoc(semaRef));
      } else if (auto RD = dyn_cast<CXXRecordDecl>(DC)) {
        auto RDQType = clad_compat::getCanonicalTagType(C, RD);
        auto RDTypeSourceInfo = C.getTrivialTypeSourceInfo(RDQType);
        clad_compat::CSS_ExtendType(CSS, C, /*KWLoc=*/noLoc,
                                    RDTypeSourceInfo->getTypeLoc(),
                                    /*ColonColonLoc=*/noLoc);
      } else if (addGlobalNS && isa<TranslationUnitDecl>(DC)) {
        CSS.MakeGlobal(C, /*ColonColonLoc=*/noLoc);
      }
    }

    const DeclContext* GetCustomDerivativeLookupContext(const Decl* Found) {
      const DeclContext* DC = Found->getDeclContext();
      if (DC->isFunctionOrMethod())
        if (const auto* ND = dyn_cast<NamedDecl>(Found))
          DC = ND->getUnderlyingDecl()->getDeclContext();
      return DC;
    }

    DeclContext* FindDeclContext(clang::Sema& semaRef, clang::DeclContext* DC1,
                                 const clang::DeclContext* DC2) {
      llvm::SmallVector<const clang::DeclContext*, 4> contexts;
      assert((isa<NamespaceDecl>(DC1) || isa<TranslationUnitDecl>(DC1)) &&
             "DC1 can only be extended if it is a "
             "namespace or translation unit decl.");
      while (DC2) {
        // If somewhere along the way we reach DC1, then we can break the loop.
        if (DC2->Equals(DC1))
          break;
        if (isa<TranslationUnitDecl>(DC2))
          break;
        if (isa<LinkageSpecDecl>(DC2)) {
          DC2 = DC2->getParent();
          continue;
        }
        if (DC2->isInlineNamespace()) {
          // Inline namespace can be skipped from context, because its members
          // are automatically searched from the parent namespace.
          // This will also help us to deal with intermediate inline namespaces
          // like std::__1::, as present in std functions for libc++.
          DC2 = DC2->getParent();
          continue;
        }
        // We don't want to 'extend' the DC1 context with class declarations.
        // There are 2 main reasons for this:
        // - Class declaration context cannot be extended the way namespace
        // declaration contexts can.
        //
        // - Primary usage of `FindDeclarationContext` is to create the correct
        // declaration context for searching some particular custom derivative.
        // But for class functions, we would 'need' to create custom derivative
        // in the original declaration context only (We don't support custom
        // derivatives for class functions yet). We cannot use the default
        // context that starts from `clad::custom_derivatives::`. This is
        // because custom derivatives of class functions need to have same
        // access permissions as the original member function.
        //
        // We may need to change this behaviour if in the future
        // `FindDeclarationContext` function is being used for some place other
        // than finding custom derivative declaration context as well.
        //
        // Silently return nullptr if DC2 contains any CXXRecord declaration
        // context.
        if (isa<CXXRecordDecl>(DC2))
          return nullptr;
        assert(isa<NamespaceDecl>(DC2) &&
               "DC2 should only consists of namespace, CXXRecord and "
               "translation unit declaration context.");
        contexts.push_back(DC2);
        DC2 = DC2->getParent();
      }
      DeclContext* DC = DC1;
      for (int i = contexts.size() - 1; i >= 0; --i) {
        const auto* ND = cast<NamespaceDecl>(contexts[i]);
        if (ND->getIdentifier())
          DC = LookupNSD(semaRef, ND->getIdentifier()->getName(),
                         /*shouldExist=*/false, DC1);
        if (!DC)
          return nullptr;
        DC1 = DC;
      }
      return DC->getPrimaryContext();
    }

    LookupResult LookupQualifiedName(llvm::StringRef name, clang::Sema& S,
                                     clang::DeclContext* DC) {
      ASTContext& C = S.getASTContext();
      DeclarationName declName = &C.Idents.get(name);
      LookupResult Result(S, declName, SourceLocation(),
                          Sema::LookupOrdinaryName);
      if (!DC)
        DC = C.getTranslationUnitDecl();
      S.LookupQualifiedName(Result, DC);

      if (auto* CXXRD = dyn_cast<CXXRecordDecl>(DC))
        Result.setNamingClass(CXXRD);

      return Result;
    }

    /// Whether code in `Where` can name `T` as it is spelled. decltype and
    /// typeof sugar is spelled as its expression, whose names may resolve only
    /// where it was written. A pointer or function type is as nameable as its
    /// parts. Otherwise what has to be reachable is the head
    /// of the spelling -- the typedef, using declaration or tag it names: not
    /// local to a function `Where` is outside of; where it is a non-public
    /// member, declared in a class enclosing `Where`; and where it prints
    /// unqualified, declared in a scope enclosing `Where`.
    static bool isSpellableFrom(QualType T, const DeclContext* Where) {
      const NamedDecl* D = nullptr;
      bool Unqualified = false;
      const Type* Ty = T.getTypePtr();
      for (;;) {
        if (isa<DecltypeType, TypeOfExprType>(Ty))
          return false;
#if CLANG_VERSION_MAJOR >= 22
        // The size_t clang gives sizeof prints as __size_t, which no code
        // declares (llvm/llvm-project#143653).
        if (isa<PredefinedSugarType>(Ty))
          return false;
#endif
        D = clad_compat::getSpelledName(Ty, Unqualified);
        if (D)
          break;
        QualType Next = Ty->getLocallyUnqualifiedSingleStepDesugaredType();
        if (Next.getTypePtr() == Ty)
          break;
        Ty = Next.getTypePtr();
      }
      auto IsSpellable = [Where](QualType P) {
        return isSpellableFrom(P, Where);
      };
      if (const auto* PT = dyn_cast<PointerType>(Ty))
        return IsSpellable(PT->getPointeeType());
      if (const auto* FPT = dyn_cast<FunctionProtoType>(Ty))
        return IsSpellable(FPT->getReturnType()) &&
               llvm::all_of(FPT->param_types(), IsSpellable);
      if (D && Unqualified) {
        // Inline and anonymous namespaces, and linkage specifications, make
        // their names visible in the enclosing scope.
        const DeclContext* DC = D->getDeclContext()->getRedeclContext();
        while (const auto* NS = dyn_cast<NamespaceDecl>(DC)) {
          if (!NS->isInline() && !NS->isAnonymousNamespace())
            break;
          DC = NS->getParent()->getRedeclContext();
        }
        if (Where ? !DC->Encloses(Where) : !DC->isTranslationUnit())
          return false;
      }
      for (; D; D = dyn_cast<NamedDecl>(D->getDeclContext())) {
        const DeclContext* DC = D->getDeclContext();
        if (DC->isFunctionOrMethod() && !(Where && DC->Encloses(Where)))
          return false;
        AccessSpecifier AS = D->getAccess();
        if (AS != AS_public && AS != AS_none && !(Where && DC->Encloses(Where)))
          return false;
      }
      return true;
    }

    Expr*
    BuildDeclarationNameExpr(Sema& S, const CXXScopeSpec& SS, LookupResult& R,
                             bool ADL,
                             const TemplateArgumentListInfo* TemplateArgs) {
      if (!TemplateArgs)
        return S.BuildDeclarationNameExpr(SS, R, ADL).get();
      // Clang drops, without a word, template arguments whose angle brackets
      // have no location.
      assert(TemplateArgs->getLAngleLoc().isValid() &&
             "template arguments need a location");
      return S
          .BuildTemplateIdExpr(SS, /*TemplateKWLoc=*/{}, R, ADL, TemplateArgs)
          .get();
    }

    const LambdaExpr* getLambdaInit(const VarDecl* VD) {
      const Expr* Init = VD ? VD->getInit() : nullptr;
      if (!Init)
        return nullptr;
      if (const auto* EWC = dyn_cast<ExprWithCleanups>(Init))
        Init = EWC->getSubExpr();
      return dyn_cast<LambdaExpr>(Init->IgnoreImplicit());
    }

    QualType getUnsignedType(QualType T, const ASTContext& C) {
      T = T.getNonReferenceType().getUnqualifiedType();
      if (clad_compat::isPromotableIntegerType(C, T))
        T = C.getPromotedIntegerType(T);
      return T->isUnsignedIntegerType() ? T : C.getCorrespondingUnsignedType(T);
    }

    QualType getSpellableType(QualType T, const DeclContext* Where,
                              const ASTContext& C) {
      for (QualType Cur = T;;) {
        if (isSpellableFrom(Cur, Where))
          return Cur;
        QualType Next = Cur.getSingleStepDesugaredType(C);
        if (Next != Cur) {
          Cur = Next;
          continue;
        }
        // No sugar is left to choose from: spell the parts instead.
        auto Spell = [&](QualType P) { return getSpellableType(P, Where, C); };
        const Type* Ty = Cur.getTypePtr();
        QualType R;
        if (const auto* PT = dyn_cast<PointerType>(Ty)) {
          R = C.getPointerType(Spell(PT->getPointeeType()));
        } else if (const auto* FPT = dyn_cast<FunctionProtoType>(Ty)) {
          llvm::SmallVector<QualType, 4> Params;
          for (QualType P : FPT->param_types())
            Params.push_back(Spell(P));
          R = C.getFunctionType(Spell(FPT->getReturnType()), Params,
                                FPT->getExtProtoInfo());
        } else {
          return T;
        }
        return C.getQualifiedType(R, Cur.getLocalQualifiers());
      }
    }

    FunctionDecl* ResolveOverload(Sema& S, Expr* lookup,
                                  llvm::MutableArrayRef<Expr*> args) {
      OverloadCandidateSet Candidates(noLoc, OverloadCandidateSet::CSK_Normal);
      if (lookup->hasPlaceholderType(BuiltinType::Overload)) {
        auto* ULE =
            cast<UnresolvedLookupExpr>(OverloadExpr::find(lookup).Expression);
        ExprResult result;
        S.buildOverloadedCallSet(S.getScopeForContext(S.CurContext), lookup,
                                 ULE, args, noLoc, &Candidates, &result);
      } else {
        auto* FD = cast<FunctionDecl>(cast<DeclRefExpr>(lookup)->getDecl());
        S.AddOverloadCandidate(FD, DeclAccessPair::make(FD, AS_public), args,
                               Candidates);
      }
      OverloadCandidateSet::iterator Best = nullptr;
      if (Candidates.BestViableFunction(S, lookup->getExprLoc(), Best) !=
          OR_Success)
        return nullptr;
      return Best->Function;
    }

    NamespaceDecl* LookupNSD(Sema& S, llvm::StringRef namespc, bool shouldExist,
                             DeclContext* DC) {
      ASTContext& C = S.getASTContext();
      if (!DC)
        DC = C.getTranslationUnitDecl();
      // Find the builtin derivatives/numerical diff namespace
      DeclarationName Name = &C.Idents.get(namespc);
      LookupResult R(S, Name, SourceLocation(), Sema::LookupNamespaceName,
                     CLAD_COMPAT_Sema_ForVisibleRedeclaration);
      S.LookupQualifiedName(R, DC,
                            /*allowBuiltinCreation*/ false);
      if (!shouldExist && R.empty())
        return nullptr;
      assert(!R.empty() && "Cannot find the specified namespace!");
      NamespaceDecl* ND = cast<NamespaceDecl>(R.getFoundDecl());
      return cast<NamespaceDecl>(ND->getPrimaryContext());
    }

    StringLiteral* CreateStringLiteral(ASTContext& C, llvm::StringRef str) {
      // Copied and adapted from clang::Sema::ActOnStringLiteral.
      QualType CharTyConst = C.CharTy.withConst();
      QualType StrTy = clad_compat::getConstantArrayType(
          C, CharTyConst, llvm::APInt(/*numBits=*/32, str.size() + 1),
          /*SizeExpr=*/nullptr,
          /*ASM=*/clad_compat::ArraySizeModifier_Normal,
          /*IndexTypeQuals*/ 0);
      StringLiteral* SL = StringLiteral::Create(
          C, str,
          /*Kind=*/clad_compat::StringLiteralKind_Ordinary,
          /*Pascal=*/false, StrTy, noLoc);
      return SL;
    }

    bool IsSameParam(const ValueDecl* A, const ValueDecl* B) {
      const auto* PA = dyn_cast_or_null<ParmVarDecl>(A);
      const auto* PB = dyn_cast_or_null<ParmVarDecl>(B);
      if (A == B || !PA || !PB)
        return A == B;
      const auto* FA = dyn_cast<FunctionDecl>(PA->getDeclContext());
      const auto* FB = dyn_cast<FunctionDecl>(PB->getDeclContext());
      return FA && FB && FA->getCanonicalDecl() == FB->getCanonicalDecl() &&
             PA->getFunctionScopeIndex() == PB->getFunctionScopeIndex();
    }

    bool isArrayOrPointerType(clang::QualType QT) {
      return QT->isArrayType() || QT->isPointerType();
    }

    bool canUseHessianVectorProducts(const clang::FunctionDecl* FD) {
      // The wrapper passes tangents and adjoints by position and the hessian
      // matrix has no place for `this`.
      if (const auto* MD = dyn_cast<CXXMethodDecl>(FD))
        if (MD->isInstance())
          return false;
      for (const ParmVarDecl* PVD : FD->parameters()) {
        QualType T = PVD->getType();
        // The wrapper needs one tangent per parameter: a parameter the
        // pushforward's signature filter skips leaves the wrapper and the
        // pushforward disagreeing on positions.
        if (!IsDifferentiableType(T))
          return false;
        // A reference tangent can be neither reseeded between directions nor
        // zero-initialized for a parameter no direction runs through.
        if (T->isReferenceType())
          return false;
      }
      return true;
    }

    bool isLinearConstructor(const clang::CXXConstructorDecl* CD,
                             const clang::ASTContext& C) {
      // Trivial constructors are linear
      if (CD->isTrivial())
        return true;
      // If the body is not empty, the constructor is not considered linear
      if (!isa<CompoundStmt>(CD->getBody()))
        return false;
      auto* CS = cast<CompoundStmt>(CD->getBody());
      if (!CS->body_empty())
        return false;
      // If some of the inits is non-linear, the constructor is not
      for (CXXCtorInitializer* CI : CD->inits()) {
        Expr* init = CI->getInit()->IgnoreImplicit();
        Expr::EvalResult dummy;
        if (!(isa<DeclRefExpr>(init) || isa<CXXConstructExpr>(init) ||
              init->EvaluateAsConstantExpr(dummy, C)))
          return false;
      }
      // The constructor is linear
      return true;
    }

    bool isNoOpDestructorCall(const clang::CallExpr* CE) {
      if (isa<CXXPseudoDestructorExpr>(CE->getCallee()))
        return true;
      // A trivial destructor runs no code; Sema does not even define one
      // unless it is exported.
      const auto* DD =
          dyn_cast_or_null<CXXDestructorDecl>(CE->getDirectCallee());
      return DD && DD->isTrivial();
    }

    bool isAddressOfCall(const clang::CallExpr* CE) {
      const FunctionDecl* FD = CE->getDirectCallee();
      if (!FD || CE->getNumArgs() != 1)
        return false;
      if (FD->getBuiltinID() == Builtin::BI__builtin_addressof)
        return true;
      // libstdc++ forwards std::addressof to std::__addressof.
      return FD->isInStdNamespace() && FD->getDeclName().isIdentifier() &&
             (FD->getName() == "addressof" || FD->getName() == "__addressof");
    }

    bool constructorReverseForwIsElidable(const clang::CXXConstructorDecl* CD,
                                          const clang::ASTContext& C) {
      const CXXRecordDecl* RD = CD->getParent();
      if (CD->isCopyOrMoveConstructor() && CD->isTrivial())
        return true;
      if (RD->isAggregate())
        return true;
      if (utils::unwrapIfSingleStmt(CD->getBody()))
        return false;
      bool isZeroOrCopyCtor = true;
      for (CXXCtorInitializer* CI : CD->inits()) {
        if (CI->isMemberInitializer()) {
          QualType memberTy = CI->getMember()->getType();
          if (memberTy->isPointerType() || memberTy->isLValueReferenceType())
            continue;
        }
        Expr* init = CI->getInit()->IgnoreImplicit();
        Expr::EvalResult value;
        bool isZero = false;
        if (init->EvaluateAsConstantExpr(value, C)) {
          const auto* val = &value.Val;
          if (val->isArray() && val->hasArrayFiller())
            val = &val->getArrayFiller();
          if (val->isInt())
            isZero = val->getInt() == 0;
          else if (val->isFloat())
            isZero = val->getFloat().isZero();
        }

        // A base or member built by a constructor that does more than copy
        // its arguments, such as check them, cannot be built again from
        // zero adjoints either.
        const auto* CCE = dyn_cast<CXXConstructExpr>(init);
        if (CCE &&
            !constructorReverseForwIsElidable(CCE->getConstructor(), C)) {
          isZeroOrCopyCtor = false;
          break;
        }
        if (!(isa<DeclRefExpr>(init) || CCE || isZero)) {
          isZeroOrCopyCtor = false;
          break;
        }
      }
      return isZeroOrCopyCtor;
    }

    void getRecordDeclFields(
        const clang::RecordDecl* RD,
        llvm::SmallVectorImpl<const clang::FieldDecl*>& fields) {
      for (const auto* field : RD->fields())
        fields.push_back(field);
      if (const auto* CRD = dyn_cast<CXXRecordDecl>(RD))
        for (const CXXBaseSpecifier& base : CRD->bases())
          if (const auto* baseRT = base.getType()->getAs<clang::RecordType>())
            getRecordDeclFields(baseRT->getDecl(), fields);
    }

    clang::DeclarationNameInfo BuildDeclarationNameInfo(clang::Sema& S,
                                                        llvm::StringRef name) {
      ASTContext& C = S.getASTContext();
      IdentifierInfo* II = &C.Idents.get(name);
      return DeclarationNameInfo(II, noLoc);
    }

    bool IsRealFunction(const clang::FunctionDecl* FD, const CallExpr* CE) {
      if (isa<CXXMethodDecl>(FD) || !FD->getReturnType()->isRealType())
        return false;
      if (FD->isVariadic() && CE && CE->getNumArgs() > FD->getNumParams())
        return false;
      for (auto PVD : FD->parameters()) {
        if (!PVD->getType()->isRealType())
          return false;
      }
      return true;
    }

    const FunctionDecl* GetNumDiffTarget(Sema& S, const FunctionDecl* FD,
                                         const CallExpr* CE) {
      if (!IsRealFunction(FD, CE))
        return nullptr;
      const Builtin::Context& BI = S.getASTContext().BuiltinInfo;
      auto addressable = [&](const FunctionDecl* F) {
        unsigned ID = F->getBuiltinID();
        return !ID || clad_compat::isDirectlyAddressable(BI, ID);
      };
      if (addressable(FD))
        return FD;
      // A builtin with no `__builtin_` prefix names itself, which the lookup
      // below finds and skips as unaddressable.
      StringRef Name = FD->getName();
      Name.consume_front("__builtin_");
      LookupResult R(S, &S.getASTContext().Idents.get(Name), noLoc,
                     Sema::LookupOrdinaryName);
      S.LookupQualifiedName(R, S.getASTContext().getTranslationUnitDecl());
      // The library function itself, as clang knows it, not some other
      // function that happens to share its name.
      for (const NamedDecl* D : R) {
        const auto* Lib = dyn_cast<FunctionDecl>(D->getUnderlyingDecl());
        if (Lib && Lib->getBuiltinID() && addressable(Lib) &&
            Lib->getNumParams() == FD->getNumParams())
          return Lib;
      }
      return nullptr;
    }

    bool IsReferenceOrPointerArg(const Expr* arg) {
      // The argument is passed by reference if it's an L-value
      // and the parameter type is L-value too.
      const Expr* subExpr = arg->IgnoreImplicit();
      if (const auto* DAE = dyn_cast<CXXDefaultArgExpr>(subExpr))
        subExpr = DAE->getExpr()->IgnoreImplicit();
      bool isRefType = arg->isGLValue() && subExpr->isGLValue();
      return isRefType || isArrayOrPointerType(arg->getType());
    }

    bool isSameCanonicalType(clang::QualType T1, clang::QualType T2) {
      return T1.getCanonicalType() == T2.getCanonicalType();
    }

    MemberExpr* BuildMemberExpr(Sema& semaRef, Scope* S, Expr* base,
                                llvm::StringRef memberName) {
      UnqualifiedId id;
      id.setIdentifier(GetIdentifierInfo(semaRef, memberName), noLoc);
      CXXScopeSpec SS;
      bool isArrow = base->getType()->isPointerType();
      base = ParenthesizeMemberBase(semaRef, base);
      auto ME =
          semaRef
              .ActOnMemberAccessExpr(S, base, noLoc,
                                     isArrow ? tok::TokenKind::arrow
                                             : tok::TokenKind::period,
                                     SS, noLoc, id, /*ObjCImpDecl=*/nullptr)
              .getAs<MemberExpr>();
      return ME;
    }

    SourceLocation GetValidSLoc(Sema& semaRef) {
      auto& SM = semaRef.getSourceManager();
      return SM.getLocForStartOfFile(SM.getMainFileID());
    }

    clang::ParenExpr* BuildParenExpr(clang::Sema& semaRef, clang::Expr* E) {
      return semaRef.ActOnParenExpr(noLoc, noLoc, E).getAs<ParenExpr>();
    }

    Expr* ParenthesizeMemberBase(Sema& semaRef, Expr* base) {
      // A member access binds tighter than a prefix, binary or conditional
      // operator, a C-style cast or a new-expression, so such a base needs
      // parentheses to print back the same expression: `(&f)->x`, not `&f->x`.
      const Expr* B = base->IgnoreImplicit();
      const auto* UO = dyn_cast<UnaryOperator>(B);
      const auto* OCE = dyn_cast<CXXOperatorCallExpr>(B);
      bool postfixOCE = OCE && (OCE->getOperator() == OO_Call ||
                                OCE->getOperator() == OO_Subscript ||
                                OCE->getOperator() == OO_Arrow);
      if ((UO && !UO->isPostfix()) || (OCE && !postfixOCE) ||
          isa<BinaryOperator, AbstractConditionalOperator, CStyleCastExpr,
              CXXNewExpr>(B))
        return BuildParenExpr(semaRef, base);
      return base;
    }

    clang::IdentifierInfo* GetIdentifierInfo(Sema& semaRef,
                                             llvm::StringRef identifier) {
      ASTContext& C = semaRef.getASTContext();
      return &C.Idents.get(identifier);
    }

    clang::ParmVarDecl*
    BuildParmVarDecl(clang::Sema& semaRef, clang::DeclContext* DC,
                     clang::IdentifierInfo* II, clang::QualType T,
                     clang::StorageClass SC, clang::Expr* defArg,
                     clang::TypeSourceInfo* TSI, clang::SourceLocation Loc) {
      ASTContext& C = semaRef.getASTContext();
      if (!TSI)
        TSI = C.getTrivialTypeSourceInfo(T, noLoc);
      if (Loc.isInvalid())
        Loc = utils::GetValidSLoc(semaRef);
      ParmVarDecl* PVD =
          ParmVarDecl::Create(C, DC, Loc, Loc, II, T, TSI, SC, defArg);
      return PVD;
    }

    void SetParams(FunctionDecl* FD, llvm::ArrayRef<ParmVarDecl*> params) {
      FD->setParams(params);
      // Scope depth is 0: these belong to a plain function, not to a nested
      // function prototype.
      for (unsigned i = 0; i < params.size(); ++i)
        params[i]->setScopeInfo(/*scopeDepth=*/0, /*parameterIndex=*/i);
    }

    clang::QualType GetValueType(clang::QualType T) {
      QualType valueType = T;
      if (T->isPointerType())
        valueType = T->getPointeeType();
      else if (T->isReferenceType())
        valueType = T.getNonReferenceType();
      else if (const auto* AT = dyn_cast<clang::ArrayType>(T))
        valueType = AT->getElementType();
      return valueType;
    }

    clang::QualType GetNonConstValueType(clang::QualType T) {
      QualType valueType = GetValueType(T);
      valueType.removeLocalConst();
      // If the const-ness of the type is hidden with sugar, e.g.
      // `class_name<double>::const_value_type`, the approach above
      // does not work and we have to desugar the type explicitly.
      QualType canonicalType = valueType.getCanonicalType();
      if (canonicalType.isConstQualified()) {
        canonicalType.removeLocalConst();
        return canonicalType;
      }
      return valueType;
    }

    bool IsStaticMethod(const clang::FunctionDecl* FD) {
      if (auto MD = dyn_cast<CXXMethodDecl>(FD))
        return MD->isStatic();
      return false;
    }

    bool IsCladValueAndPushforwardType(clang::QualType T) {
      return T.getAsString().find("ValueAndPushforward") !=
             std::string::npos;
    }

    clang::QualType GetPullbackStatePayload(clang::QualType T) {
      const auto* Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
          T.getCanonicalType()->getAsCXXRecordDecl());
      if (!Spec || Spec->getName() != "pullback_state")
        return {};
      // Guard against a same-named type in another namespace.
      const auto* ND = dyn_cast_or_null<NamespaceDecl>(Spec->getDeclContext());
      if (!ND || ND->getName() != "clad")
        return {};
      const TemplateArgumentList& Args = Spec->getTemplateArgs();
      if (Args.size() == 0 || Args[0].getKind() != TemplateArgument::Type)
        return {};
      return Args[0].getAsType();
    }

    clang::SourceRange GetValidSRange(clang::Sema& semaRef) {
      SourceLocation validSL = GetValidSLoc(semaRef);
      return SourceRange(validSL, validSL);
    }

    CXXNewExpr* BuildCXXNewExpr(Sema& semaRef, QualType qType,
                                clang::Expr* arraySize, Expr* initializer,
                                clang::TypeSourceInfo* TSI,
                                clang::MultiExprArg ArgExprs) {
      auto& C = semaRef.getASTContext();
      if (!TSI)
        TSI = C.getTrivialTypeSourceInfo(qType);
      if (clad_compat::isa_and_nonnull<ImplicitValueInitExpr>(initializer))
        // If the initializer is an implicit value init expression, then
        // we don't need to pass it explicitly to the CXXNewExpr. As, clang
        // internally adds it when initializer is ParenListExpr and
        // DirectInitRange is valid.
        initializer = semaRef.ActOnParenListExpr(noLoc, noLoc, {}).get();
      auto newExpr =
          semaRef
              .BuildCXXNew(
                  SourceRange(), false, noLoc, ArgExprs, noLoc, SourceRange(),
                  qType, TSI,
                  arraySize ? arraySize : clad_compat::llvm_Optional<Expr*>(),
                  initializer ? GetValidSRange(semaRef) : SourceRange(),
                  initializer)
              .getAs<CXXNewExpr>();
      return newExpr;
    }

    /// Removes the local const qualifiers from a QualType and returns a new
    /// type.
    clang::QualType getNonConstType(clang::QualType T, clang::Sema& S) {
      bool isLValueRefType = T->isLValueReferenceType();
      if (const auto* CAT = llvm::dyn_cast<clang::ConstantArrayType>(T)) {
        QualType elemType = getNonConstType(GetNonConstValueType(T), S);
        T = S.getASTContext().getConstantArrayType(
            elemType, CAT->getSize(), CAT->getSizeExpr(),
            CAT->getSizeModifier(), CAT->getIndexTypeCVRQualifiers());
      } else if (const auto* VAT =
                     llvm::dyn_cast<clang::VariableArrayType>(T)) {
        QualType elemType = getNonConstType(GetNonConstValueType(T), S);
        T = S.getASTContext().getVariableArrayType(
            elemType, VAT->getSizeExpr(), VAT->getSizeModifier(),
            VAT->getIndexTypeCVRQualifiers()
                CLAD_COMPAT_CLANG21_StringLiteralParamsRange);
      }
      T = T.getNonReferenceType();
      bool isConstPtrType =
          T->isPointerType() && T->getPointeeType().isConstQualified();
      if (isConstPtrType)
        T = T->getPointeeType();
      clang::Qualifiers quals(T.getQualifiers());
      quals.removeConst();
      clang::QualType nonConstType =
          S.BuildQualifiedType(T.getUnqualifiedType(), noLoc, quals);
      if (isConstPtrType)
        nonConstType = S.getASTContext().getPointerType(nonConstType);
      if (isLValueRefType)
        return S.getASTContext().getLValueReferenceType(nonConstType);
      return nonConstType;
    }
    clang::Expr* BuildStaticCastToRValue(clang::Sema& semaRef, clang::Expr* E) {
      ASTContext& C = semaRef.getASTContext();
      QualType T = E->getType();
      T = T.getNonReferenceType();
      T = C.getRValueReferenceType(T);
      TypeSourceInfo* TSI = C.getTrivialTypeSourceInfo(T);
      Expr* rvalueCastE =
          semaRef
              .BuildCXXNamedCast(noLoc, tok::TokenKind::kw_static_cast, TSI, E,
                                 noLoc, noLoc)
              .get();
      return rvalueCastE;
    }

    Expr* BuildResultMember(Sema& S, Scope* Sc, Expr* Base,
                            llvm::StringRef Name) {
      MemberExpr* ME = BuildMemberExpr(S, Sc, Base, Name);
      if (ME && ME->getMemberDecl()->getType()->isRValueReferenceType())
        return BuildStaticCastToRValue(S, ME);
      return ME;
    }

    bool IsRValue(const clang::Expr* E) {
      return clad_compat::IsPRValue(E) || E->isXValue();
    }

    void AppendIndividualStmts(llvm::SmallVectorImpl<clang::Stmt*>& block,
                               clang::Stmt* S) {
      if (auto CS = dyn_cast_or_null<CompoundStmt>(S))
        for (auto stmt : CS->body())
          block.push_back(stmt);
      else if (S)
        block.push_back(S);
    }

    MemberExpr*
    BuildMemberExpr(clang::Sema& semaRef, clang::Scope* S, clang::Expr* base,
                    llvm::ArrayRef<clang::StringRef> fields) {
      MemberExpr* ME = nullptr;
      for (auto field : fields) {
        ME = BuildMemberExpr(semaRef, S, base, field);
        base = ME;
      }
      return ME;
    }

    clang::FieldDecl* LookupDataMember(clang::Sema& semaRef, clang::RecordDecl* RD,
                          llvm::StringRef name) {
      LookupResult R(semaRef, BuildDeclarationNameInfo(semaRef, name),
                     Sema::LookupNameKind::LookupMemberName);
      CXXScopeSpec CSS;
      semaRef.LookupQualifiedName(R, RD, CSS);
      if (R.empty())
        return nullptr;
      assert(R.isSingleResult() && "Lookup in valid classes should always "
                                   "return a single data member result.");
      auto D = R.getFoundDecl();
      // We are looking data members only!
      if (auto FD = dyn_cast<FieldDecl>(D))
        return FD;
      return nullptr;
    }

    bool IsValidMemExprPath(clang::Sema& semaRef, clang::RecordDecl* RD,
                     llvm::ArrayRef<llvm::StringRef> fields) {
      for (std::size_t i = 0; i < fields.size(); ++i) {
        FieldDecl* FD = LookupDataMember(semaRef, RD, fields[i]);
        if (!FD)
          return false;
        if (FD->getType()->isRecordType())
          RD = FD->getType()->getAsCXXRecordDecl();
        // Current Field declaration is not of record type, therefore
        // it cannot have any field within it. And any member access
        // ('.') expression would be an invalid path.
        else if (i != fields.size() - 1)
          return false;
      }
      return true;
    }

    clang::QualType
    ComputeMemExprPathType(clang::Sema& semaRef, clang::RecordDecl* RD,
                           llvm::ArrayRef<llvm::StringRef> fields) {
      assert(IsValidMemExprPath(semaRef, RD, fields) &&
             "Invalid field path specified!");
      QualType T =
          clad_compat::getCanonicalTagType(semaRef.getASTContext(), RD);
      for (auto field : fields) {
        auto FD = LookupDataMember(semaRef, RD, field);
        if (FD->getType()->isRecordType())
          RD = FD->getType()->getAsCXXRecordDecl();
        T = FD->getType();
      }
      return T;
    }

    bool hasNonDifferentiableAttribute(const clang::Decl* D) {
      for (auto* Attr : D->specific_attrs<clang::AnnotateAttr>())
        if (Attr->getAnnotation() == "non_differentiable")
          return true;
      if (const auto* VD = dyn_cast<VarDecl>(D)) {
        QualType VDElemTy = utils::GetValueType(VD->getType());
        const CXXRecordDecl* RD = VDElemTy->getAsCXXRecordDecl();
        if (RD && clad::utils::hasNonDifferentiableAttribute(RD))
          return true;
      }
      return false;
    }

    bool isNonDifferentiableType(clang::Sema& S,
                                 const clang::CXXRecordDecl* RD) {
      // A type is non-differentiable (opaque) when it carries the
      // `non_differentiable` annotation. For a type the user owns the attribute
      // sits on the type itself; for a foreign type it cannot, so the opt-out
      // is expressed on a clad::Tag<T> specialization instead (see
      // STLBuiltins.h). Either way clad never clones the type's member bodies
      // to synthesize a derivative, which for library internals is ill-formed
      // (see DiffCollector::VisitCXXConstructExpr). A custom derivative, if
      // present, still wins: it is looked up first, so the marker only
      // suppresses the body-clone fallback.
      if (!RD)
        return false;
      if (hasNonDifferentiableAttribute(RD))
        return true;
      // Out-of-line opt-out: the attribute lives on clad::Tag<RD>. Completing
      // the specialization instantiates a matching partial specialization's
      // attribute onto it (Tag's primary template is an empty class, so
      // completion never fails); then read the attribute off it.
      QualType TagTy = GetCladTagOfType(
          S, clad_compat::getRecordType(S.getASTContext(), RD));
      S.isCompleteType(GetValidSLoc(S), TagTy);
      const auto* TagRD = TagTy->getAsCXXRecordDecl();
      return TagRD && hasNonDifferentiableAttribute(TagRD);
    }

    bool hasNoPrimalTapeAttribute(clang::Sema& S,
                                  const clang::CXXRecordDecl* RD) {
      if (!RD)
        return false;
      auto hasMarker = [](const CXXRecordDecl* Record) {
        for (const auto* Attr : Record->specific_attrs<AnnotateAttr>())
          if (Attr->getAnnotation() == "no_primal_tape")
            return true;
        return false;
      };
      if (hasMarker(RD))
        return true;
      QualType TagTy = GetCladTagOfType(
          S, clad_compat::getRecordType(S.getASTContext(), RD));
      S.isCompleteType(GetValidSLoc(S), TagTy);
      const auto* TagRD = TagTy->getAsCXXRecordDecl();
      return TagRD && hasMarker(TagRD);
    }

    bool callOperatesOnNonDifferentiableType(clang::Sema& S,
                                             const clang::CallExpr* CE) {
      // Extract the type the call operates on -- the declaring class of a
      // member call, or the first argument of a free operator (`os << x`) --
      // and ask whether it is non-differentiable. See the header for why this
      // is narrower than hasNonDifferentiableAttribute(Expr) and why callers
      // skip on it rather than set the nonDiff flag.
      const clang::FunctionDecl* FD = CE->getDirectCallee();
      if (const auto* MD = dyn_cast_or_null<clang::CXXMethodDecl>(FD))
        if (isNonDifferentiableType(S, MD->getParent()))
          return true;
      if (FD && FD->isOverloadedOperator() && CE->getNumArgs() >= 1) {
        QualType T = CE->getArg(0)->getType().getNonReferenceType();
        if (isNonDifferentiableType(S, T->getAsCXXRecordDecl()))
          return true;
      }
      return false;
    }

    bool hasElidableReverseForwAttribute(const clang::Decl* D) {
      for (auto* Attr : D->specific_attrs<clang::AnnotateAttr>())
        if (Attr->getAnnotation() == "elidable_reverse_forw")
          return true;
      return false;
    }

    bool hasNonDifferentiableAttribute(const clang::Expr* E) {
      // Check MemberExpr
      if (const clang::MemberExpr* ME = clang::dyn_cast<clang::MemberExpr>(E)) {
        // Check attribute of the member declaration
        if (auto* memberDecl = ME->getMemberDecl()) {
          if (hasNonDifferentiableAttribute(memberDecl))
            return true;
        }

        // Check attribute of the base class
        if (auto* classType = ME->getBase()->getType()->getAsCXXRecordDecl()) {
          if (hasNonDifferentiableAttribute(classType))
            return true;
        }
      }
      // Check CallExpr
      else if (const clang::CallExpr* CE =
                   clang::dyn_cast<clang::CallExpr>(E)) {
        // Check if the function is non-differentiable
        if (auto FD = CE->getDirectCallee()) {
          if (hasNonDifferentiableAttribute(FD))
            return true;
          // Nothing runs after a call that does not return, such as the
          // library's throw of an out-of-range error: there is nothing of it
          // to differentiate.
          if (FD->isNoReturn())
            return true;
        }

        // Check if the base class is non-differentiable
        if (const auto* ME = dyn_cast<CXXMemberCallExpr>(CE)) {
          if (auto* classType = ME->getImplicitObjectArgument()
                                    ->getType()
                                    ->getAsCXXRecordDecl()) {
            if (hasNonDifferentiableAttribute(classType))
              return true;
          }
        }
      } else if (const auto* CXXCE =
                     clang::dyn_cast<clang::CXXConstructExpr>(E)) {
        if (auto* typeDecl = CXXCE->getType()->getAsCXXRecordDecl())
          if (hasNonDifferentiableAttribute(typeDecl))
            return true;
      }
      // If E is not a MemberExpr or CallExpr or doesn't have a
      // non-differentiable attribute
      return false;
    }

    void GetInnermostReturnExpr(const clang::Expr* E,
                                llvm::SmallVectorImpl<clang::Expr*>& Exprs) {
      struct Finder : public StmtVisitor<Finder> {
        llvm::SmallVectorImpl<clang::Expr*>& m_Exprs;

      public:
        Finder(clang::Expr* E, llvm::SmallVectorImpl<clang::Expr*>& Exprs)
            : m_Exprs(Exprs) {
          Visit(E);
        }

        void VisitBinaryOperator(clang::BinaryOperator* BO) {
          if (BO->isAssignmentOp() || BO->isCompoundAssignmentOp())
            Visit(BO->getLHS());
        }

        void VisitConditionalOperator(clang::ConditionalOperator* CO) {
          // FIXME: in cases like (cond ? x : y) = 2; both x and y will be
          // stored.
          Visit(CO->getTrueExpr());
          Visit(CO->getFalseExpr());
        }

        void VisitUnaryOperator(clang::UnaryOperator* UnOp) {
          auto opCode = UnOp->getOpcode();
          if (opCode == clang::UO_PreInc || opCode == clang::UO_PreDec)
            Visit(UnOp->getSubExpr());
          else if (opCode == UnaryOperatorKind::UO_Real ||
                   opCode == UnaryOperatorKind::UO_Imag) {
            /// FIXME: Considering real/imaginary part atomic is
            /// not always correct since the subexpression can
            /// be more complex than just a DeclRefExpr.
            /// (e.g. `__real (n++ ? z1 : z2)`)
            m_Exprs.push_back(UnOp);
          } else if (opCode == UnaryOperatorKind::UO_Deref)
            m_Exprs.push_back(UnOp);
        }

        void VisitDeclRefExpr(clang::DeclRefExpr* DRE) {
          m_Exprs.push_back(DRE);
        }

        void VisitParenExpr(clang::ParenExpr* PE) { Visit(PE->getSubExpr()); }

        void VisitMemberExpr(clang::MemberExpr* ME) { m_Exprs.push_back(ME); }

        void VisitArraySubscriptExpr(clang::ArraySubscriptExpr* ASE) {
          m_Exprs.push_back(ASE);
        }

        void VisitImplicitCastExpr(clang::ImplicitCastExpr* ICE) {
          Visit(ICE->getSubExpr());
        }
      };
      // FIXME: Fix the constness on the callers of this function.
      Finder finder(const_cast<clang::Expr*>(E), Exprs);
    }

    bool IsAutoOrAutoPtrType(QualType T) {
      if (isa<clang::AutoType>(T))
        return true;

      if (const auto* const pointerType = dyn_cast<clang::PointerType>(T))
        return IsAutoOrAutoPtrType(pointerType->getPointeeType());

      return false;
    }

    bool UsefulToStore(const Expr* E) {
      assert(E && "Must be non-null.");
      E = E->IgnoreParenImpCasts();
      // FIXME: find a more general way to determine that or add more options.
      if (isa<DeclRefExpr>(E) || isa<FloatingLiteral>(E) ||
          isa<IntegerLiteral>(E))
        return false;
      if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
        auto OpKind = UO->getOpcode();
        if (OpKind == UO_Plus || OpKind == UO_Minus)
          return UsefulToStore(UO->getSubExpr());
        return UO->isIncrementDecrementOp();
      }
      if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
        return UsefulToStore(ASE->getBase()) || UsefulToStore(ASE->getIdx());
      // A conversion between scalars, such as `double(2)`, costs no more than
      // its operand.
      if (const auto* CE = dyn_cast<CastExpr>(E))
        if (CE->getType()->isScalarType() &&
            CE->getSubExpr()->getType()->isScalarType())
          return UsefulToStore(CE->getSubExpr());
      return true;
    }

    bool ContainsFunctionCalls(const clang::Stmt* S) {
      class CallExprFinder : public RecursiveASTVisitor<CallExprFinder> {
      public:
        bool hasCallExpr = false;

        bool VisitCallExpr(CallExpr* CE) {
          hasCallExpr = true;
          return false;
        }
      };
      CallExprFinder finder;
      finder.TraverseStmt(const_cast<Stmt*>(S));
      return finder.hasCallExpr;
    }

    void SetSwitchCaseSubStmt(SwitchCase* SC, Stmt* subStmt) {
      if (auto* caseStmt = dyn_cast<CaseStmt>(SC))
        caseStmt->setSubStmt(subStmt);
      else
        cast<DefaultStmt>(SC)->setSubStmt(subStmt);
    }

    bool IsZeroOrNullValue(const clang::Expr* E) {
      if (!E)
        return true;
      if (const auto* ICE = dyn_cast<ImplicitCastExpr>(E))
        return IsZeroOrNullValue(ICE->getSubExpr());
      if (isa<CXXNullPtrLiteralExpr>(E))
        return true;
      if (const auto* FL = dyn_cast<FloatingLiteral>(E))
        return FL->getValue().isZero();
      if (const auto* IL = dyn_cast<IntegerLiteral>(E))
        return IL->getValue() == 0;
      if (const auto* SL = dyn_cast<StringLiteral>(E))
        return SL->getLength() == 0;
      return false;
    }

    bool IsZeroOrNullValue(const clang::Expr* E, const clang::ASTContext& C) {
      // Handles a null E too, so the dereference below is safe.
      if (IsZeroOrNullValue(E))
        return true;
      QualType T = E->getType();
      // Evaluation is a whole-expression constant fold, so it is only correct
      // to read the result as "this is zero" when the expression cannot
      // observe or change anything on the way; EvaluateAs* refuse side
      // effects by default.
      if (T->isRealFloatingType()) {
        llvm::APFloat F(0.);
        return E->EvaluateAsFloat(F, C) && F.isZero();
      }
      if (T->isIntegralOrEnumerationType()) {
        Expr::EvalResult R;
        return E->EvaluateAsInt(R, C) && R.Val.getInt() == 0;
      }
      return false;
    }

    bool IsMemoryDeallocationFunction(const clang::FunctionDecl* FD) {
      if (FD->getNameAsString() == "cudaFree")
        return true;
      return FD->getBuiltinID() == Builtin::ID::BIfree;
    }

    bool isNonConstReferenceType(clang::QualType QT) {
      return QT->isReferenceType() &&
             !QT.getNonReferenceType().isConstQualified();
    }

    bool CanReturnOutputTangent(const clang::FunctionDecl* FD) {
      if (!FD->getReturnType()->isVoidType())
        return false;
      const auto* MD = dyn_cast<clang::CXXMethodDecl>(FD);
      return !MD || MD->isStatic();
    }

    void CollectOutputParams(
        const clang::FunctionDecl* FD,
        llvm::SmallVectorImpl<const clang::ParmVarDecl*>& outputParams) {
      for (const clang::ParmVarDecl* PVD : FD->parameters()) {
        clang::QualType T = PVD->getType();
        if (!T->isLValueReferenceType() || !isNonConstReferenceType(T))
          continue;
        // Floating point, not isRealType: that is also true of an integer and
        // of a complete unscoped enum, and neither is a tangent anyone asked
        // for. Counting them costs twice. An enum is not differentiable, so no
        // tangent is ever built for it and asking for one later finds nothing;
        // and an `int&` a function writes its iteration count through would
        // make an ordinary one-output function look like it has two. The
        // traits side asks std::is_floating_point, and the two have to agree.
        if (T.getNonReferenceType()->isRealFloatingType())
          outputParams.push_back(PVD);
      }
    }

    bool reachesNoOtherMemory(const ASTContext& C, QualType T) {
      T = C.getBaseElementType(T);
      if (T->isArithmeticType() || T->isEnumeralType())
        return true;
      const auto* RD = T->getAsCXXRecordDecl();
      return RD && RD->hasDefinition() && !RD->getNumBases() &&
             !RD->isUnion() && !RD->isPolymorphic() &&
             llvm::all_of(RD->fields(), [&C](const FieldDecl* F) {
               return reachesNoOtherMemory(C, F->getType());
             });
    }

    bool hasElementAccessor(const CXXRecordDecl* RD) {
      RD = RD->getDefinition();
      return llvm::any_of(RD->methods(), [](const CXXMethodDecl* MD) {
        return MD->getOverloadedOperator() == OO_Subscript && MD->isConst() &&
               MD->getReturnType()->isLValueReferenceType();
      });
    }

    bool isClassifiedContiguous(Sema& S, const CXXRecordDecl* RD) {
      TemplateDecl* Check =
          LookupTemplateDeclInCladNamespace(S, "contiguous_container_check");
      ASTContext& C = S.getASTContext();
      QualType T = InstantiateTemplate(
          S, Check, {clad_compat::getRecordType(C, RD->getCanonicalDecl())});
      // Completing the type instantiates the check.
      const auto* Inst = S.isCompleteType(GetValidSLoc(S), T)
                             ? T->getAsCXXRecordDecl()
                             : nullptr;
      DeclContext::lookup_result Found;
      if (Inst)
        Found = Inst->lookup(&C.Idents.get("value"));
      const auto* VD =
          Found.empty() ? nullptr : dyn_cast<VarDecl>(Found.front());
      const APValue* V = VD ? VD->evaluateValue() : nullptr;
      return V && V->isInt() && V->getInt().getBoolValue();
    }

    namespace {
    /// Walks the body of a method that may be a pure element accessor. What
    /// it reads to pick the element must be its own parameters and locals or
    /// constants: an adjoint object's members hold no indices, and a global
    /// may change before the reverse sweep calls the accessor again.
    class ElementAccessorChecker
        : public RecursiveASTVisitor<ElementAccessorChecker> {
      const FunctionDecl* m_Def;
      const ASTContext& m_Context;
      /// The members the method returns, or whose elements it returns.
      llvm::SmallPtrSet<const MemberExpr*, 2> m_Returned;

      /// Whether \p E designates a member of the object, or an element of a
      /// member array: `m_a[i]`, `this->m_a[i][j]`. Not `m_p[i]` for a
      /// pointer m_p, which reaches memory outside the object.
      bool designatesMember(const Expr* E) {
        E = E->IgnoreParenImpCasts();
        if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
          const Expr* Base = ASE->getBase()->IgnoreParenImpCasts();
          return Base->getType()->isArrayType() && designatesMember(Base);
        }
        const auto* ME = dyn_cast<MemberExpr>(E);
        if (!ME || !isa<FieldDecl>(ME->getMemberDecl()) ||
            !isa<CXXThisExpr>(ME->getBase()->IgnoreParenImpCasts()))
          return false;
        m_Returned.insert(ME);
        return true;
      }

      /// Whether \p E names a parameter or a non-static local of the method.
      bool isOwnVar(const Expr* E) const {
        const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
        const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
        return VD && VD->getDeclContext() == m_Def && VD->hasLocalStorage();
      }

      bool fail() { return Pure = false; }

    public:
      bool Pure = true;
      bool Returns = false;
      ElementAccessorChecker(const FunctionDecl* Def)
          : m_Def(Def), m_Context(Def->getASTContext()) {}

      // What computing an index and returning an element is written with.
      // Anything else, a call or a construction among them, may have an
      // effect.
      bool VisitStmt(Stmt* S) {
        return isa<CompoundStmt, DeclStmt, IfStmt, NullStmt, ReturnStmt,
                   DeclRefExpr, MemberExpr, CXXThisExpr, ArraySubscriptExpr,
                   IntegerLiteral, CharacterLiteral, CXXBoolLiteralExpr,
                   ParenExpr, ImplicitCastExpr, CStyleCastExpr,
                   CXXStaticCastExpr, CXXFunctionalCastExpr, UnaryOperator,
                   BinaryOperator, ConditionalOperator, ConstantExpr,
                   SubstNonTypeTemplateParmExpr, UnaryExprOrTypeTraitExpr>(S) ||
               fail();
      }
      bool VisitUnaryOperator(UnaryOperator* UO) {
        return !UO->isIncrementDecrementOp() || isOwnVar(UO->getSubExpr()) ||
               fail();
      }
      bool VisitBinaryOperator(BinaryOperator* BO) {
        return !BO->isAssignmentOp() || isOwnVar(BO->getLHS()) || fail();
      }
      // A return is visited before what it returns, so the members it
      // returns are known when the walk reaches them.
      bool VisitReturnStmt(ReturnStmt* RS) {
        Returns = true;
        return (RS->getRetValue() && designatesMember(RS->getRetValue())) ||
               fail();
      }
      bool VisitMemberExpr(MemberExpr* ME) {
        return m_Returned.contains(ME) || fail();
      }
      bool VisitDeclRefExpr(DeclRefExpr* DRE) {
        const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
        return !VD || isOwnVar(DRE) ||
               VD->isUsableInConstantExpressions(m_Context) || fail();
      }
    };
    } // namespace

    bool isPureElementAccessor(const CXXMethodDecl* MD) {
      // A conversion is named by its type, not chosen by arguments.
      if (!MD || !MD->isInstance() || MD->isVirtual() || !MD->hasBody() ||
          isa<CXXConversionDecl>(MD) ||
          !MD->getReturnType()->isLValueReferenceType() ||
          MD->getReturnType().getNonReferenceType()->isRecordType() ||
          llvm::any_of(MD->parameters(), [](const ParmVarDecl* P) {
            return !P->getType()->isIntegralOrEnumerationType();
          }))
        return false;
      const FunctionDecl* Def = nullptr;
      const Stmt* Body = MD->getBody(Def);
      ElementAccessorChecker Check(Def);
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      Check.TraverseStmt(const_cast<Stmt*>(Body));
      return Check.Pure && Check.Returns;
    }

    const Expr* splitMethodCall(const CallExpr* CE,
                                llvm::ArrayRef<const Expr*>& Args) {
      Args = llvm::ArrayRef<const Expr*>(CE->getArgs(), CE->getNumArgs());
      if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
        return MCE->getImplicitObjectArgument();
      const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE);
      if (!OCE || !isa_and_nonnull<CXXMethodDecl>(OCE->getDirectCallee()))
        return nullptr;
      Args = Args.drop_front();
      return OCE->getArg(0);
    }

    bool isPureElementAccess(const Expr* E, const ASTContext& C) {
      const auto* CE = dyn_cast<CallExpr>(E->IgnoreParens());
      llvm::ArrayRef<const Expr*> Args;
      const Expr* Obj = CE ? splitMethodCall(CE, Args) : nullptr;
      if (!Obj)
        return false;
      const auto* MD = cast<CXXMethodDecl>(CE->getDirectCallee());
      const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE);
      bool Accessor = isPureElementAccessor(MD) ||
                      (OCE && OCE->getOperator() == OO_Subscript &&
                       MD->getReturnType()->isLValueReferenceType() &&
                       hasElementAccessor(MD->getParent()));
      auto HasSideEffects = [&C](const Expr* A) {
        return A->HasSideEffects(C);
      };
      return Accessor && !HasSideEffects(Obj) &&
             llvm::none_of(Args, HasSideEffects);
    }

    bool isCopyable(const clang::CXXRecordDecl* RD) {
      if (RD->defaultedCopyConstructorIsDeleted())
        return false;
      // Not copyable if every declared copy ctor is deleted or non-public.
      // (A type may still be copyable if it has another public copy ctor.)
      bool sawCopyCtor = false;
      bool hasUsableCopyCtor = false;
      for (const clang::CXXConstructorDecl* Ctor : RD->ctors()) {
        if (!Ctor->isCopyConstructor())
          continue;
        sawCopyCtor = true;
        if (!Ctor->isDeleted() && Ctor->getAccess() == clang::AS_public)
          hasUsableCopyCtor = true;
      }
      if (sawCopyCtor && !hasUsableCopyCtor)
        return false;
      if (RD->hasUserDeclaredCopyConstructor()) {
        std::string qualifiedName = RD->getQualifiedNameAsString();
        // FIXME: I don't know why Clang things that unique_ptr has
        // user-declared copy constructor.
        if (qualifiedName == "std::unique_ptr")
          return false;
      }
      return true;
    }

    bool isStdThreadLike(const CXXRecordDecl* RD) {
      // std::thread only; std::jthread not covered yet.
      return RD && RD->isInStdNamespace() && RD->getName() == "thread";
    }

    bool isStdReferenceWrapper(QualType QT) {
      QT = QT.getNonReferenceType().getUnqualifiedType();
      if (const auto* RD = QT->getAsCXXRecordDecl())
        return RD->isInStdNamespace() && RD->getName() == "reference_wrapper";
      return false;
    }

    static const FunctionDecl* findCallOperator(Sema& SemaRef,
                                                CXXRecordDecl* RD) {
      // Differentiating std::function's type-erased operator() is useless.
      if (RD->isInStdNamespace() && RD->getName() == "function")
        return nullptr;
      DeclarationName DN =
          SemaRef.getASTContext().DeclarationNames.getCXXOperatorName(OO_Call);
      LookupResult R(SemaRef, DN, noLoc, Sema::LookupMemberName);
      R.suppressDiagnostics();
      SemaRef.LookupQualifiedName(R, RD);
      if (!R.isSingleResult())
        return nullptr;
      const auto* MD = dyn_cast<CXXMethodDecl>(R.getFoundDecl());
      if (!MD || !MD->isDefined())
        return nullptr;
      return MD;
    }

    const FunctionDecl* resolveThreadCallable(Sema& SemaRef, const Expr* E) {
      E = E->IgnoreParenImpCasts();
      // Move/copy of std::thread is not a worker callable.
      if (const auto* RD =
              E->getType().getNonReferenceType()->getAsCXXRecordDecl())
        if (isStdThreadLike(RD))
          return nullptr;
      // `&f` for a function f. A pointer to a member function takes its object
      // as the next argument, which a functor does not.
      if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
        const auto* DRE =
            dyn_cast<DeclRefExpr>(UO->getSubExpr()->IgnoreParens());
        const auto* FD = DRE ? dyn_cast<FunctionDecl>(DRE->getDecl()) : nullptr;
        if (UO->getOpcode() == UO_AddrOf && FD && !isa<CXXMethodDecl>(FD))
          return FD;
        return nullptr;
      }
      if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
        if (const auto* FD = dyn_cast<FunctionDecl>(DRE->getDecl()))
          return FD;
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
          QualType Ty = VD->getType().getNonReferenceType();
          if (auto* RD = Ty->getAsCXXRecordDecl())
            return findCallOperator(SemaRef, RD);
        }
      }
      if (auto* RD = E->getType().getNonReferenceType()->getAsCXXRecordDecl())
        return findCallOperator(SemaRef, RD);
      return nullptr;
    }

    NamespaceDecl* GetCladNamespace(Sema& S) {
      DeclarationName CladName = &S.getASTContext().Idents.get("clad");
      LookupResult CladR(S, CladName, noLoc, Sema::LookupNamespaceName,
                         CLAD_COMPAT_Sema_ForVisibleRedeclaration);
      S.LookupQualifiedName(CladR, S.getASTContext().getTranslationUnitDecl());
      assert(!CladR.empty() && "cannot find clad namespace");
      return cast<NamespaceDecl>(CladR.getFoundDecl());
    }

    LookupResult tryLookupCladMethod(Sema& S, llvm::StringRef name) {
      return LookupQualifiedName(name, S, GetCladNamespace(S));
    }

    Expr* getZeroInit(QualType T, Sema& S) {
      // FIXME: Consolidate other uses of synthesizeLiteral for creation 0 or 1.
      if (T->isVoidType() || isa<VariableArrayType>(T))
        return nullptr;
      if ((T->isScalarType() || T->isPointerType()) && !T->isReferenceType())
        return ConstantFolder::synthesizeLiteral(T, S.getASTContext(),
                                                 /*val=*/0);
      if (isa<ConstantArrayType>(T)) {
        Expr* zero =
            ConstantFolder::synthesizeLiteral(T, S.getASTContext(), /*val=*/0);
        return S.ActOnInitList(noLoc, {zero}, noLoc).get();
      }
      if (const auto* RD = T->getAsCXXRecordDecl())
        if (RD->hasDefinition() && !RD->isUnion() && RD->isAggregate()) {
          llvm::SmallVector<Expr*, 4> adjParams;
          for (const FieldDecl* FD : RD->fields())
            adjParams.push_back(getZeroInit(FD->getType(), S));
          return S.ActOnInitList(noLoc, adjParams, noLoc).get();
        }
      return S.ActOnInitList(noLoc, {}, noLoc).get();
    }

    QualType InstantiateTemplate(Sema& S, TemplateDecl* CladClassDecl,
                                 TemplateArgumentListInfo& TLI) {
      // This will instantiate tape<T> type and return it.
      QualType TT = clad_compat::CheckTemplateIdType(
          S, TemplateName(CladClassDecl), GetValidSLoc(S), TLI);
      // Get clad namespace and its identifier clad::.
      CXXScopeSpec CSS;
      CSS.Extend(S.getASTContext(), GetCladNamespace(S), GetValidSLoc(S),
                 GetValidSLoc(S));
      clad_compat::NestedNameSpecifierTy NS = CSS.getScopeRep();

      // Create elaborated type with namespace specifier,
      // i.e. class<T> -> clad::class<T>
      return clad_compat::getElaboratedType(
          S.getASTContext(), clad_compat::ElaboratedTypeKeyword_None, NS, TT);
    }

    clang::QualType GetRestoreTrackerType(clang::Sema& S) {
      NamespaceDecl* CladNS = GetCladNamespace(S);
      CXXScopeSpec CSS;
      CSS.Extend(S.getASTContext(), CladNS, noLoc, noLoc);
      DeclarationName TrackerName =
          &S.getASTContext().Idents.get("restore_tracker");
      LookupResult TrackerR(S, TrackerName, noLoc, Sema::LookupUsingDeclName,
                            CLAD_COMPAT_Sema_ForVisibleRedeclaration);
      S.LookupQualifiedName(TrackerR, CladNS, CSS);
      assert(!TrackerR.empty() && "cannot find clad::restore_tracker");

      // This will instantiate restore_tracker<T> type and return it.
      auto* RD = cast<RecordDecl>(TrackerR.getFoundDecl());
      ASTContext& C = S.getASTContext();
      QualType T = clad_compat::getRecordType(C, RD);
      // Get clad namespace and its identifier clad::.
      clad_compat::NestedNameSpecifierTy NS = CSS.getScopeRep();

      // Create elaborated type with namespace specifier,
      // i.e. class<T> -> clad::class<T>
      T = clad_compat::getElaboratedType(
          C, clad_compat::ElaboratedTypeKeyword_None, NS, T);
      return T;
    }

    TemplateDecl* LookupTemplateDeclInCladNamespace(Sema& S,
                                                    llvm::StringRef ClassName) {
      NamespaceDecl* CladNS = GetCladNamespace(S);
      CXXScopeSpec CSS;
      CSS.Extend(S.getASTContext(), CladNS, noLoc, noLoc);
      DeclarationName TapeName = &S.getASTContext().Idents.get(ClassName);
      LookupResult TapeR(S, TapeName, noLoc, Sema::LookupUsingDeclName,
                         CLAD_COMPAT_Sema_ForVisibleRedeclaration);
      S.LookupQualifiedName(TapeR, CladNS, CSS);
      assert(!TapeR.empty() && isa<TemplateDecl>(TapeR.getFoundDecl()) &&
             "cannot find clad::tape");
      return cast<TemplateDecl>(TapeR.getFoundDecl());
    }

    static bool MatchFunctionTypeWithQualifiedParams(Sema& S,
                                                     QualType ExpectedFnTy,
                                                     QualType CandidateFnTy) {
      ASTContext& C = S.getASTContext();
      if (C.hasSameFunctionTypeIgnoringExceptionSpec(ExpectedFnTy,
                                                     CandidateFnTy))
        return true;

      const auto* Expected = ExpectedFnTy->getAs<FunctionProtoType>();
      const auto* Candidate = CandidateFnTy->getAs<FunctionProtoType>();
      if (!Expected || !Candidate ||
          Expected->getNumParams() != Candidate->getNumParams())
        return false;

      for (unsigned I = 0; I < Expected->getNumParams(); ++I) {
        QualType From = Expected->getParamType(I);
        QualType To = Candidate->getParamType(I);
        bool ObjCLifetimeConversion = false;
        if (!C.hasSameType(From, To) &&
            !S.IsQualificationConversion(From, To, /*CStyle=*/false,
                                         ObjCLifetimeConversion))
          return false;
      }

      QualType CandidateWithExpectedParams = C.getFunctionType(
          Candidate->getReturnType(), Expected->getParamTypes(),
          Candidate->getExtProtoInfo());
      return C.hasSameFunctionTypeIgnoringExceptionSpec(
          ExpectedFnTy, CandidateWithExpectedParams);
    }

    Expr* MatchOverloadType(Sema& S, QualType FnTy, LookupResult& Overloads,
                            TemplateSpecCandidateSet& FailedCandidates) {
      CXXScopeSpec SS;
      ASTContext& C = S.getASTContext();
      // Check if any of the custom derivative signature satisfy the
      // requirements.
      for (LookupResult::iterator I = Overloads.begin(), E = Overloads.end();
           I != E; ++I) {
        NamedDecl* candidate = I.getDecl();
        // Shadow decls don't provide enough information, go to the actual decl.
        if (auto* usingShadow = dyn_cast<UsingShadowDecl>(candidate))
          candidate = usingShadow->getTargetDecl();

        // Overload is a template, try to match the signature.
        if (auto* FTD = dyn_cast<FunctionTemplateDecl>(candidate)) {
          FunctionDecl* Specialization = nullptr;
          sema::TemplateDeductionInfo Info(FailedCandidates.getLocation());
          TemplateArgumentListInfo ExplicitTemplateArgs;
          auto TDK = S.DeduceTemplateArguments(FTD, &ExplicitTemplateArgs, FnTy,
                                               Specialization, Info);

          // Instantiation with the required signature succeeded.
          if (TDK == clad_compat::CLAD_COMPAT_TemplateSuccess)
            return BuildDeclarationNameExpr(S, SS, Overloads);

          FailedCandidates.addCandidate().set(
              I.getPair(), FTD->getTemplatedDecl(),
              MakeDeductionFailureInfo(C, TDK, Info));

          // Instantiation of parameters suceeded but clang doesn't consider
          // deduction successful because of the auto return type.
          if (Specialization && !Specialization->isTemplated() &&
              Specialization->getReturnType()->isUndeducedAutoType())
            return BuildDeclarationNameExpr(S, SS, Overloads);
        }
        auto* FD = dyn_cast<FunctionDecl>(candidate);
        if (!FD)
          continue;
        // Overload is just a FunctionDecl, check if the signature matches.
        if (MatchFunctionTypeWithQualifiedParams(S, FnTy, FD->getType()))
          return BuildDeclarationNameExpr(S, SS, Overloads);
      }
      return nullptr;
    }

    void DiagnoseSignatureMismatch(Sema& S, QualType FnTy,
                                   const LookupResult& Overloads) {
      ASTContext& C = S.getASTContext();
      std::string Name = Overloads.getLookupName().getAsString();
      unsigned noteId = S.Diags.getCustomDiagID(
          DiagnosticsEngine::Note,
          "candidate '%0'"
          "%select{| has different class%diff{ (expected $ but has $)|}1,2"
          "| has different number of parameters (expected %2 but has %3)"
          "| has type mismatch at %ordinal2 parameter"
          "%diff{ (expected $ but has $)|}3,4"
          "| has different return type%diff{ ($ expected but has $)|}2,3"
          "| has different qualifiers (expected %2 but found %3)"
          "| has different exception specification}1");

      for (const NamedDecl* ND : Overloads) {
        if (const auto* usingShadow = dyn_cast<UsingShadowDecl>(ND))
          ND = usingShadow->getTargetDecl();
        if (!isa<FunctionDecl>(ND))
          continue;
        const auto* FD = cast<FunctionDecl>(ND);
        auto PD = PartialDiagnostic(noteId, C.getDiagAllocator()) << Name;
        S.HandleFunctionTypeMismatch(PD, FD->getType(), FnTy);
        S.Diag(FD->getLocation(), PD);
      }
    }

    static bool holdsFloatingData(QualType T);

    bool returnsAdjoint(QualType T) {
      if (T->isPointerType())
        return true;
      // A reference to a real refers to storage the adjoint of which the
      // caller writes, const or not, lvalue or rvalue. So does a reference to
      // a class that holds reals, such as the element `const T&
      // operator[](size_t) const` returns.
      if (T->isReferenceType() && holdsFloatingData(T.getNonReferenceType()))
        return true;
      // So does a class of such references, as the pushforward of a function
      // returning one is.
      if (const auto* RD = T->getAsCXXRecordDecl())
        if (RD->hasDefinition() && !RD->field_empty() &&
            llvm::all_of(RD->fields(), [](const FieldDecl* F) {
              QualType FT = F->getType();
              return FT->isReferenceType() &&
                     FT.getNonReferenceType()->isRealFloatingType();
            }))
          return true;
      return isMemoryType(T);
    }

    bool isValueInitializable(Sema& S, QualType T) {
      T = T.getNonReferenceType();
      if (T->isIncompleteType())
        return false;
      // Only ask: an InitializationSequence diagnoses nothing until performed.
      SourceLocation Loc = noLoc;
      InitializedEntity Entity = InitializedEntity::InitializeTemporary(T);
      InitializationKind Kind = InitializationKind::CreateValue(Loc, Loc, Loc);
      InitializationSequence Seq(S, Entity, Kind, {});
      return !Seq.Failed();
    }

    bool isMemoryType(QualType T) {
      T = T.getCanonicalType();
      if (T->isReferenceType())
        return !T.getNonReferenceType().isConstQualified();
      if (T->isPointerType())
        return !T->getPointeeType().isConstQualified();
      if (const auto* RT = T->getAs<RecordType>()) {
        const RecordDecl* RD = RT->getDecl();
        if (const auto* CRD = dyn_cast<CXXRecordDecl>(RD))
          if (!isCopyable(CRD))
            return true;
        if (const auto* CRD = dyn_cast<CXXRecordDecl>(RD))
          for (const CXXBaseSpecifier& base : CRD->bases())
            if (isMemoryType(base.getType()))
              return true;
        for (const auto* field : RD->fields())
          if (isMemoryType(field->getType()))
            return true;
        return false;
      }
      return false;
    }

    FunctionDecl* LookupCladZeroLike(Sema& S, Expr* value) {
      LookupResult R = tryLookupCladMethod(S, "zero_like");
      CXXScopeSpec CSS;
      Expr* lookup = BuildDeclarationNameExpr(S, CSS, R);
      llvm::SmallVector<Expr*, 1> args{value};
      FunctionDecl* FD = ResolveOverload(S, lookup, args);
      // A function template's deduced return type may still need instantiation.
      if (FD && FD->getReturnType()->isUndeducedType() &&
          S.DeduceReturnType(FD, value->getExprLoc(), /*Diagnose=*/false))
        return nullptr;
      // An implicit conversion can make an unrelated zero_like overload
      // viable. Adjoint construction requires a new value of the primal type.
      if (!FD || !clad_compat::hasSameUnqualifiedType(
                     S.Context, FD->getReturnType(), value->getType()))
        return nullptr;
      return FD;
    }

    /// \returns true if \p FDecl is a member of std::reference_wrapper
    /// returning a const lvalue reference, i.e. `get` and the conversion to
    /// `const T&`.
    static bool isConstRefReturningRefWrapperMember(const FunctionDecl* FDecl) {
      const auto* Method = dyn_cast_or_null<CXXMethodDecl>(FDecl);
      if (!Method)
        return false;
      const CXXRecordDecl* Record = Method->getParent();
      if (!Record->isInStdNamespace() ||
          Record->getName() != "reference_wrapper")
        return false;
      QualType Ty = FDecl->getReturnType().getCanonicalType();
      return Ty->isLValueReferenceType() &&
             Ty.getNonReferenceType().isConstQualified();
    }

    bool needsReverseForw(const FunctionDecl* FDecl) {
      QualType Ret = FDecl->getReturnType();
      // reference_wrapper<const T> is not a returnsAdjoint (const T* field).
      return returnsAdjoint(Ret) || isStdReferenceWrapper(Ret) ||
             isConstRefReturningRefWrapperMember(FDecl);
    }

    bool shouldUseRestoreTracker(const FunctionDecl* FD) {
      const auto* MD = dyn_cast<CXXMethodDecl>(FD);
      if (MD && MD->isInstance() && !MD->isConst())
        return true;
      // FIXME: clad::restore_tracker is not thread-safe.
      // We shoudn't disable reverse_forw for CUDA
      if (FD->hasAttr<clang::CUDAGlobalAttr>() ||
          FD->hasAttr<clang::CUDADeviceAttr>() ||
          FD->hasAttr<clang::CUDAHostAttr>())
        return false;
      for (const ParmVarDecl* PVD : FD->parameters()) {
        // Some functions (like in Kokkos) have dummy parameters for
        // metaprogramming. They don't have names and are not unused. They are
        // not essential for the analysis but sometimes, due to pointer types
        // like `enable_if<...>::type*`, can unnecessarily trigger reverse_forw.
        if (PVD->getDeclName().isEmpty())
          continue;
        QualType paramTy = PVD->getType();
        if (paramTy->isReferenceType() &&
            paramTy.getNonReferenceType()->isRealType())
          continue;
        if (isMemoryType(paramTy))
          return true;
      }
      return false;
    }

    /// The object a local std::reference_wrapper was constructed from, or null
    /// if it is a parameter or that cannot be told.
    static const Expr* getLocalWrapperReferent(const Expr* wrapper) {
      while (true) {
        const auto* DRE = dyn_cast<DeclRefExpr>(wrapper->IgnoreParenImpCasts());
        const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
        if (!VD || isa<ParmVarDecl>(VD) || !VD->hasLocalStorage() ||
            !VD->getInit() || !isStdReferenceWrapper(VD->getType()))
          return nullptr;
        const auto* CE =
            dyn_cast<CXXConstructExpr>(VD->getInit()->IgnoreImplicit());
        if (!CE || CE->getNumArgs() == 0)
          return nullptr;
        const Expr* arg = CE->getArg(0);
        if (!isStdReferenceWrapper(arg->getType()))
          return arg;
        wrapper = arg;
      }
    }

    bool mayRebindReferenceWrapper(const Stmt* body) {
      // Reading or copying a wrapper only needs it const.
      class Finder : public RecursiveASTVisitor<Finder> {
        llvm::SmallPtrSet<const Expr*, 8> m_ConstUses;

      public:
        bool found = false;
        bool VisitImplicitCastExpr(ImplicitCastExpr* ICE) {
          if (ICE->getType().isConstQualified())
            m_ConstUses.insert(ICE->getSubExpr()->IgnoreParens());
          return true;
        }
        bool VisitDeclRefExpr(DeclRefExpr* DRE) {
          if (isStdReferenceWrapper(DRE->getType()) &&
              !DRE->getType().isConstQualified() && !m_ConstUses.contains(DRE))
            found = true;
          return !found;
        }
      } finder;
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      finder.TraverseStmt(const_cast<Stmt*>(body));
      return !body || finder.found;
    }

    bool designatesLocallyOwnedStorage(const clang::Expr* E,
                                       bool asPointerValue,
                                       bool followLocalReferences,
                                       bool followLocalWrappers) {
      bool peeled = asPointerValue;
      if (asPointerValue) {
        // `&lvalue` passed as a pointer designates that lvalue directly.
        const auto* UO =
            dyn_cast<clang::UnaryOperator>(E->IgnoreParenImpCasts());
        if (UO && UO->getOpcode() == clang::UO_AddrOf)
          return designatesLocallyOwnedStorage(UO->getSubExpr(),
                                               /*asPointerValue=*/false,
                                               followLocalReferences,
                                               followLocalWrappers);
      }
      while (true) {
        E = E->IgnoreParens();
        // A pointer loaded from anything but a variable of its own, such as
        // `ptrs[0]` or `h.p`, may point anywhere.
        if (const auto* ICE = dyn_cast<clang::ImplicitCastExpr>(E))
          if (ICE->getCastKind() == clang::CK_LValueToRValue &&
              ICE->getType()->isPointerType() &&
              !isa<clang::DeclRefExpr>(ICE->getSubExpr()->IgnoreParens()))
            return false;
        E = E->IgnoreParenImpCasts();
        if (const auto* UO = dyn_cast<clang::UnaryOperator>(E)) {
          peeled |= UO->getOpcode() == clang::UO_Deref;
          E = UO->getSubExpr();
        } else if (const auto* ASE = dyn_cast<clang::ArraySubscriptExpr>(E)) {
          peeled = true;
          E = ASE->getBase();
        } else if (const auto* OCE = dyn_cast<clang::CXXOperatorCallExpr>(E)) {
          if (OCE->getNumArgs() == 0)
            return false;
          peeled = true;
          E = OCE->getArg(0);
        } else if (const auto* MCE = dyn_cast<clang::CXXMemberCallExpr>(E)) {
          // A std::reference_wrapper, like a reference member, may be bound
          // anywhere. A local one that is never rebound designates what it was
          // constructed from.
          const Expr* obj = MCE->getImplicitObjectArgument();
          if (isStdReferenceWrapper(obj->getType())) {
            const Expr* referent =
                followLocalWrappers ? getLocalWrapperReferent(obj) : nullptr;
            return referent && designatesLocallyOwnedStorage(
                                   referent, /*asPointerValue=*/false,
                                   followLocalReferences, followLocalWrappers);
          }
          peeled = true;
          E = MCE->getImplicitObjectArgument();
        } else if (const auto* ME = dyn_cast<clang::MemberExpr>(E)) {
          // A reference member, such as `h.r`, may be bound anywhere.
          if (ME->getMemberDecl()->getType()->isReferenceType())
            return false;
          peeled |= ME->isArrow();
          E = ME->getBase();
        } else {
          break;
        }
      }
      const auto* DRE = dyn_cast<clang::DeclRefExpr>(E);
      const auto* VD = DRE ? dyn_cast<clang::VarDecl>(DRE->getDecl()) : nullptr;
      // A local reference (not a parameter) designates whatever its
      // initializer does: `int& r = i;` names i's storage. What was peeled
      // off the reference applies to the initializer.
      if (followLocalReferences && VD && VD->getType()->isReferenceType() &&
          VD->hasLocalStorage() && !isa<clang::ParmVarDecl>(VD) &&
          VD->getInit())
        return designatesLocallyOwnedStorage(VD->getInit(),
                                             /*asPointerValue=*/peeled,
                                             followLocalReferences,
                                             followLocalWrappers);
      if (!VD || !VD->hasLocalStorage() || VD->getType()->isReferenceType())
        return false;
      // The variable's own slot (no indirection peeled) always has automatic
      // storage duration, even for a pointer variable. Storage reached
      // through the variable is only owned when the variable is not a
      // pointer or reference into memory owned elsewhere.
      // FIXME: a local pointer that provably holds the address of a local
      // (`T* p = &t;`) reaches storage that does die with the function, but
      // proving it needs points-to information, so such storage is still
      // reported as caller-visible.
      if (!peeled)
        return true;
      return !VD->getType()->isPointerType();
    }

    bool allocatesIntoRecordParam(const FunctionDecl* FD) {
      for (const ParmVarDecl* PVD : FD->parameters()) {
        QualType T = PVD->getType().getCanonicalType();
        if (T->isPointerType() || T->isReferenceType()) {
          QualType pointee = T->isPointerType() ? T->getPointeeType()
                                                : T.getNonReferenceType();
          if (pointee.isConstQualified())
            continue;
          if (pointee->getAs<RecordType>() && isMemoryType(pointee))
            return true;
        }
      }
      return false;
    }

    bool hasMemoryTypeParams(const FunctionDecl* FD) {
      if (const auto* MD = dyn_cast<CXXMethodDecl>(FD))
        if (MD->isInstance() && !MD->isConst())
          return true;
      for (const ParmVarDecl* PVD : FD->parameters())
        if (isMemoryType(PVD->getType()))
          return true;
      return false;
    }

    QualType InstantiateTemplate(Sema& S, TemplateDecl* CladClassDecl,
                                 ArrayRef<QualType> TemplateArgs) {
      // Create a list of template arguments.
      TemplateArgumentListInfo TLI{};
      for (auto T : TemplateArgs) {
        TemplateArgument TA = T;
        TLI.addArgument(TemplateArgumentLoc(
            TA, S.getASTContext().getTrivialTypeSourceInfo(T)));
      }

      return InstantiateTemplate(S, CladClassDecl, TLI);
    }

    QualType GetCladMatrixOfType(Sema& S, clang::QualType T) {
      TemplateDecl* matrixDecl =
          utils::LookupTemplateDeclInCladNamespace(S, /*ClassName=*/"matrix");
      return InstantiateTemplate(S, matrixDecl, {T});
    }

    QualType GetCladArrayOfType(Sema& S, clang::QualType T) {
      TemplateDecl* arrayDecl =
          LookupTemplateDeclInCladNamespace(S, /*ClassName=*/"array");
      return utils::InstantiateTemplate(S, arrayDecl, {T});
    }

    // Whether T holds floating-point data, directly, in an array, or in a
    // field or base.
    static bool holdsFloatingData(QualType T) {
      T = T.getCanonicalType();
      if (const Type* Elem = T->getBaseElementTypeUnsafe())
        T = QualType(Elem, 0);
      if (T->isRealFloatingType() || T->isAnyComplexType())
        return true;
      const auto* RD = T->getAsCXXRecordDecl();
      if (!RD || !RD->hasDefinition())
        return false;
      for (const FieldDecl* FD : RD->fields())
        if (holdsFloatingData(FD->getType()))
          return true;
      for (const CXXBaseSpecifier& B : RD->bases())
        if (holdsFloatingData(B.getType()))
          return true;
      return false;
    }

    static bool OnlyCountsWith(const CXXConstructorDecl* Ctor, unsigned Idx,
                               unsigned Depth);

    /// Whether \p E is the parameter \p P itself, as it is converted.
    static bool IsParamRef(const Expr* E, const ParmVarDecl* P) {
      const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
      return DRE && DRE->getDecl() == P;
    }

    /// Whether every use of \p P in \p S is a comparison, or an argument of
    /// a constructor that only counts with it.
    static bool UsedOnlyToCount(const Stmt* S, const ParmVarDecl* P,
                                unsigned Depth) {
      if (!S)
        return true;
      if (const auto* CCE = dyn_cast<CXXConstructExpr>(S)) {
        for (unsigned I = 0, N = CCE->getNumArgs(); I < N; ++I) {
          const Expr* Arg = CCE->getArg(I);
          if (IsParamRef(Arg, P)) {
            if (!OnlyCountsWith(CCE->getConstructor(), I, Depth + 1))
              return false;
          } else if (!UsedOnlyToCount(Arg, P, Depth)) {
            return false;
          }
        }
        return true;
      }
      if (const auto* BO = dyn_cast<BinaryOperator>(S))
        if (BO->isComparisonOp())
          return (IsParamRef(BO->getLHS(), P) ||
                  UsedOnlyToCount(BO->getLHS(), P, Depth)) &&
                 (IsParamRef(BO->getRHS(), P) ||
                  UsedOnlyToCount(BO->getRHS(), P, Depth));
      if (const auto* DRE = dyn_cast<DeclRefExpr>(S))
        return DRE->getDecl() != P;
      return llvm::all_of(S->children(), [&](const Stmt* Child) {
        return UsedOnlyToCount(Child, P, Depth);
      });
    }

    static bool OnlyCountsWith(const CXXConstructorDecl* Ctor, unsigned Idx,
                               unsigned Depth) {
      const FunctionDecl* Def = nullptr;
      if (Depth > 8 || Idx >= Ctor->getNumParams() || !Ctor->hasBody(Def))
        return false;
      const auto* CD = cast<CXXConstructorDecl>(Def);
      const ParmVarDecl* P = CD->getParamDecl(Idx);
      for (const CXXCtorInitializer* Init : CD->inits()) {
        const Expr* E = Init->getInit();
        const FieldDecl* F = Init->getAnyMember();
        if (F && F->getType()->isIntegralOrEnumerationType() &&
            IsParamRef(E, P))
          continue;
        if (!UsedOnlyToCount(E, P, Depth))
          return false;
      }
      return UsedOnlyToCount(CD->getBody(), P, Depth);
    }

    bool OnlyCountsWith(const CXXConstructorDecl* Ctor, unsigned Idx) {
      return OnlyCountsWith(Ctor, Idx, /*Depth=*/0);
    }

    bool HoldsNoFloatingPoint(QualType T) {
      T = T.getNonReferenceType().getCanonicalType();
      while (const ArrayType* AT = T->getAsArrayTypeUnsafe())
        T = AT->getElementType().getCanonicalType();
      if (T->isIntegralOrEnumerationType())
        return true;
      const auto* RD = T->getAsCXXRecordDecl();
      if (!RD || !RD->hasDefinition() || RD->isLambda())
        return false;
      for (const CXXBaseSpecifier& B : RD->bases())
        if (!HoldsNoFloatingPoint(B.getType()))
          return false;
      return llvm::all_of(RD->fields(), [](const FieldDecl* F) {
        return HoldsNoFloatingPoint(F->getType());
      });
    }

    const LambdaExpr* GetCallbackLambda(const CallExpr* CE) {
      const FunctionDecl* FD = CE->getDirectCallee();
      if (!FD || isa<CXXMethodDecl>(FD) || !FD->getPrimaryTemplate() ||
          !FD->getReturnType()->isVoidType())
        return nullptr;
      const LambdaExpr* Found = nullptr;
      for (const Expr* Arg : CE->arguments()) {
        if (const LambdaExpr* LE = GetLambdaArg(Arg)) {
          if (Found)
            return nullptr;
          Found = LE;
        } else if (!HoldsNoFloatingPoint(Arg->getType())) {
          return nullptr;
        }
      }
      return Found;
    }

    const LambdaExpr* GetLambdaArg(const Expr* Arg) {
      const Expr* E = Arg->IgnoreImplicit();
      // A closure taken by value is copied from the temporary before C++17.
      if (const auto* CCE = dyn_cast<CXXConstructExpr>(E))
        if (CCE->getNumArgs() == 1)
          E = CCE->getArg(0)->IgnoreImplicit();
      return dyn_cast<LambdaExpr>(E);
    }

    bool HasControlFlow(const Stmt* S) {
      if (isa<IfStmt, ForStmt, WhileStmt, DoStmt, SwitchStmt, CXXForRangeStmt,
              GotoStmt, IndirectGotoStmt, BreakStmt, ContinueStmt, ReturnStmt,
              CXXTryStmt>(S))
        return true;
      if (const auto* CE = dyn_cast<CallExpr>(S))
        if (GetCallbackLambda(CE))
          return true;
      // A child may be absent, an omitted part of the statement.
      return llvm::any_of(S->children(), [](const Stmt* Child) {
        return Child && HasControlFlow(Child);
      });
    }

    QualType GetByteCopiedFloatingType(const CallExpr* CE) {
      const FunctionDecl* FD = CE ? CE->getDirectCallee() : nullptr;
      if (!FD || CE->getNumArgs() < 2)
        return {};
      switch (FD->getBuiltinID()) {
      case Builtin::BImemcpy:
      case Builtin::BI__builtin_memcpy:
      case Builtin::BImemmove:
      case Builtin::BI__builtin_memmove:
        break;
      default:
        return {};
      }
      // The destination, then the source, as written, before either decayed
      // or converted to `void*`.
      for (unsigned i = 0; i < 2; ++i) {
        QualType T = CE->getArg(i)->IgnoreParenImpCasts()->getType();
        if (T->isPointerType())
          T = T->getPointeeType();
        if (holdsFloatingData(T))
          return T;
      }
      return {};
    }

    CallExpr* BuildTypedByteCopy(Sema& S, const CallExpr* CE) {
      if (GetByteCopiedFloatingType(CE).isNull())
        return nullptr;
      ASTContext& C = S.getASTContext();
      // The argument as written, before its conversion to `void*`, and the
      // type of its elements. A defaulted assignment copies an array member
      // through a pointer to the array; copy the array's elements.
      auto typedArg = [&](const Expr* E, QualType& elem) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        auto* arg = const_cast<Expr*>(E->IgnoreParenImpCasts());
        QualType T = arg->getType();
        if (T->isPointerType())
          T = T->getPointeeType();
        else if (const ArrayType* AT = C.getAsArrayType(T))
          T = AT->getElementType();
        if (C.getAsArrayType(T)) {
          T = C.getBaseElementType(T);
          // Unqualified, so that the adjoint the cast is cloned onto, which is
          // never const, converts as well.
          TypeSourceInfo* TSI = C.getTrivialTypeSourceInfo(
              C.getPointerType(T.getUnqualifiedType()));
          arg = S.BuildCStyleCastExpr(noLoc, TSI, noLoc, arg).get();
        }
        elem = T.getCanonicalType().getUnqualifiedType();
        return arg;
      };
      QualType dstElem;
      QualType srcElem;
      Expr* dst = typedArg(CE->getArg(0), dstElem);
      Expr* src = typedArg(CE->getArg(1), srcElem);
      if (!dstElem->isRealFloatingType() || dstElem != srcElem)
        return nullptr;

      NamespaceDecl* CladNS = GetCladNamespace(S);
      CXXScopeSpec SS;
      SS.Extend(C, CladNS, noLoc, noLoc);
      LookupResult R(S, &C.Idents.get("byte_copy"), noLoc,
                     Sema::LookupOrdinaryName);
      S.LookupQualifiedName(R, CladNS);
      // T is deduced from the destination and the source, which hold it.
      Expr* Callee = BuildDeclarationNameExpr(S, SS, R);
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      auto* size = const_cast<Expr*>(CE->getArg(2));
      llvm::SmallVector<Expr*, 3> args{dst, src, size};
      auto* call = cast_or_null<CallExpr>(
          S.ActOnCallExpr(/*Scope=*/nullptr, Callee, noLoc, args, noLoc).get());
      // Clad may build the call after Sema instantiated what the translation
      // unit uses, and differentiates byte_copy from its body.
      if (FunctionDecl* FD = call ? call->getDirectCallee() : nullptr)
        if (!FD->isDefined())
          S.InstantiateFunctionDefinition(noLoc, FD, /*Recursive=*/true);
      return call;
    }

    bool IsDifferentiableType(QualType T) {
      QualType origType = T;
      T = T.getCanonicalType();
      // FIXME: arbitrary dimension array type as well.
      while (utils::isArrayOrPointerType(T) || T->isReferenceType())
        T = utils::GetValueType(T);
      T = T.getNonReferenceType();
      if (T->isEnumeralType())
        return false;
      if (T->isRealType() || T->isStructureOrClassType() || T->isUnionType())
        return true;
      if (origType->isPointerType() && T->isVoidType())
        return true;
      return false;
    }

    bool exprDependsOnVarDecl(const clang::Expr* E, const VarDecl* VD) {
      class DREFinder : public RecursiveASTVisitor<DREFinder> {
      public:
        DREFinder(const VarDecl* VD) : declToFind(VD) {}
        const VarDecl* declToFind;
        bool dependsOnDecl = false;

        bool VisitDeclRefExpr(DeclRefExpr* DRE) {
          if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
            if (!VD->getType()->isBuiltinType() || VD == declToFind) {
              dependsOnDecl = true;
              return false;
            }
          }
          return true;
        }
      };
      DREFinder finder(VD);
      finder.TraverseStmt(const_cast<Expr*>(E));
      return finder.dependsOnDecl;
    }

    QualType GetCladArrayRefOfType(Sema& S, QualType T) {
      TemplateDecl* arrayRefDecl = utils::LookupTemplateDeclInCladNamespace(
          S, /*ClassName=*/"array_ref");
      return utils::InstantiateTemplate(S, arrayRefDecl, {T});
    }

    QualType GetParameterDerivativeType(Sema& S, DiffMode Mode, QualType Type) {
      ASTContext& C = S.getASTContext();
      if (Mode == DiffMode::vector_pushforward || Mode == DiffMode::jacobian) {
        QualType valueType = GetNonConstValueType(Type);
        QualType resType;
        if (isArrayOrPointerType(Type)) {
          // If the parameter is a pointer or an array, then the derivative will
          // be a reference to the matrix.
          resType = GetCladMatrixOfType(S, valueType);
          resType = C.getLValueReferenceType(resType);
        } else {
          // If the parameter is not a pointer or an array, then the derivative
          // will be a clad array.
          resType = GetCladArrayOfType(S, valueType);

          // Add const qualifier if the parameter is const.
          if (Type.getNonReferenceType().isConstQualified())
            resType.addConst();

          // Add reference qualifier if the parameter is a reference.
          if (Type->isReferenceType())
            resType = C.getLValueReferenceType(resType);
        }
        if (Mode == DiffMode::jacobian)
          resType = C.getPointerType(resType.getNonReferenceType());
        return resType;
      }

      if (Mode == DiffMode::reverse || Mode == DiffMode::pullback) {
        QualType ValueType = GetNonConstValueType(Type);
        QualType nonRefValueType = ValueType.getNonReferenceType();
        return C.getPointerType(nonRefValueType);
      }

      if (Mode == DiffMode::vector_forward_mode) {
        QualType valueType = GetNonConstValueType(Type);
        if (isArrayOrPointerType(Type))
          // Generate array reference type for the derivative.
          return GetCladArrayRefOfType(S, valueType);
        // Generate pointer type for the derivative.
        return C.getPointerType(valueType);
      }

      return Type;
    }

    static bool isNAT(QualType T) {
      T = GetValueType(T);
      if (const auto* RT = T->getAs<RecordType>()) {
        const RecordDecl* RD = RT->getDecl();
        if (RD->getNameAsString() == "__nat")
          return true;
      }
      return false;
    }

    QualType
    GetDerivativeType(Sema& S, const clang::FunctionDecl* FD, DiffMode mode,
                      llvm::ArrayRef<const clang::ValueDecl*> diffParams,
                      bool forCustomDerv, bool shouldUseRestoreTracker,
                      bool isForErrorEstimation) {
      ASTContext& C = S.getASTContext();
      if (mode == DiffMode::forward) {
        // A function returning void leaves its result in a parameter, and the
        // tangent of that parameter is the only thing its derivative has to
        // give back. Returning it is what keeps the derivative reachable: the
        // signature is otherwise the primal's, so the tangent would be a local
        // the caller cannot read. More than one such parameter is left to the
        // caller of this function to diagnose -- there is no way to choose.
        if (utils::CanReturnOutputTangent(FD)) {
          llvm::SmallVector<const clang::ParmVarDecl*, 2> outputParams;
          utils::CollectOutputParams(FD, outputParams);
          // getAs looks through the sugar an attributed function type adds.
          const auto* FnProtoTy = FD->getType()->getAs<FunctionProtoType>();
          if (outputParams.size() == 1 && FnProtoTy) {
            QualType dRetTy = utils::getNonConstType(
                outputParams.front()->getType().getNonReferenceType(), S);
            return C.getFunctionType(dRetTy, FnProtoTy->getParamTypes(),
                                     FnProtoTy->getExtProtoInfo());
          }
        }
        return FD->getType();
      }

      QualType FnTy = FD->getType();

      if (const auto* AnnotatedFnTy = dyn_cast<AttributedType>(FnTy))
        FnTy = AnnotatedFnTy->getEquivalentType();

      const auto* FnProtoTy = llvm::cast<FunctionProtoType>(FnTy);
      FunctionProtoType::ExtProtoInfo EPI = FnProtoTy->getExtProtoInfo();
      llvm::SmallVector<QualType, 16> FnTypes;
      FnTypes.reserve(2 * FnProtoTy->getNumParams() + 1);
      for (QualType T : FnProtoTy->getParamTypes()) {
        // FIXME: We handle parameters with default values by setting them
        // explicitly. However, some of them have private types and cannot be
        // set. For this reason, we ignore std::__nat. We need to come up with a
        // general solution.
        if (isNAT(T))
          break;
        FnTypes.push_back(T);
      }
      if (mode == DiffMode::reverse || mode == DiffMode::pullback)
        for (QualType& T : FnTypes)
          T = utils::replaceStdInitListWithCladArray(S, T);

      QualType oRetTy = GetSignatureReturnType(S, FD);
      if (const auto* CD = dyn_cast<CXXConstructorDecl>(FD))
        oRetTy = CD->getThisType()->getPointeeType();
      QualType dRetTy = C.VoidTy;
      bool returnVoid = mode == DiffMode::reverse ||
                        mode == DiffMode::pullback ||
                        mode == DiffMode::vector_forward_mode;
      if (mode == DiffMode::reverse_mode_forward_pass) {
        if (needsReverseForw(FD) || isa<CXXConstructorDecl>(FD)) {
          TemplateDecl* valAndAdjointTempDecl =
              utils::LookupTemplateDeclInCladNamespace(S, "ValueAndAdjoint");
          // The adjoint of an rvalue reference is one too, into the adjoint
          // of what the value refers to, as for an lvalue reference.
          QualType AdjointTy = getNonConstType(oRetTy, S);
          if (oRetTy->isRValueReferenceType())
            AdjointTy = C.getRValueReferenceType(AdjointTy);
          dRetTy = utils::InstantiateTemplate(S, valAndAdjointTempDecl,
                                              {oRetTy, AdjointTy});
        } else {
          dRetTy = oRetTy;
        }
      } else if (mode == DiffMode::hessian ||
                 mode == DiffMode::hessian_diagonal) {
        QualType argTy = C.getPointerType(oRetTy);
        FnTypes.push_back(argTy);
        return C.getFunctionType(dRetTy, FnTypes, EPI);
      } else if (!returnVoid && !oRetTy->isVoidType()) {
        // Handle pushforwards
        TemplateDecl* valueAndPushforward =
            utils::LookupTemplateDeclInCladNamespace(S, "ValueAndPushforward");
        QualType PushFwdTy = utils::GetParameterDerivativeType(S, mode, oRetTy);
        dRetTy = utils::InstantiateTemplate(S, valueAndPushforward,
                                            {oRetTy, PushFwdTy});
      } else if (mode == DiffMode::pullback) {
        // Handle pullbacks
        QualType argTy = oRetTy.getNonReferenceType();
        argTy = utils::getNonConstType(argTy, S);
        if (!argTy->isVoidType() && !argTy->isPointerType() &&
            !utils::isNonConstReferenceType(oRetTy)) {
          if (isa<CXXConstructorDecl>(FD))
            argTy = C.getPointerType(argTy);
          FnTypes.push_back(argTy);
        }
      }

      // The reference to a const real, or to a const class that holds reals,
      // a reverse_forw returns may refer into a const parameter or object; its
      // adjoint refers into the adjoint of that parameter or object, which it
      // must be able to write through, as a pullback does through its pointer.
      QualType Referee = oRetTy.getNonReferenceType();
      bool AdjointRefersIntoArg = mode == DiffMode::reverse_mode_forward_pass &&
                                  oRetTy->isReferenceType() &&
                                  Referee.isConstQualified() &&
                                  holdsFloatingData(Referee);

      QualType thisTy;
      if (const auto* MD = dyn_cast<CXXMethodDecl>(FD)) {
        const CXXRecordDecl* RD = MD->getParent();
        if (MD->isInstance() && !RD->isLambda() && mode != DiffMode::jacobian &&
            !isa<CXXConstructorDecl>(MD)) {
          thisTy = MD->getThisType();
          QualType dthisTy = utils::GetParameterDerivativeType(S, mode, thisTy);
          if (AdjointRefersIntoArg)
            dthisTy =
                C.getPointerType(getNonConstType(dthisTy->getPointeeType(), S));
          FnTypes.push_back(dthisTy);
          if (MD->isConst()) {
            QualType constObjTy = C.getConstType(thisTy->getPointeeType());
            thisTy = C.getPointerType(constObjTy);
          }
        }
      }

      // Iterate over all but the "this" type and extend the signature to add
      // the extra parameters.
      for (size_t i = 0, e = FnProtoTy->getNumParams(); i < e; ++i) {
        // FIXME: We handle parameters with default values by setting them
        // explicitly. However, some of them have private types and cannot be
        // set. For this reason, we ignore std::__nat. We need to come up with a
        // general solution.
        if (isNAT(FnProtoTy->getParamType(i)))
          break;
        QualType PVDTy = FnTypes[i];
        if (mode == DiffMode::jacobian &&
            !(utils::isArrayOrPointerType(PVDTy) || PVDTy->isReferenceType()))
          continue;
        // FIXME: Make this system consistent across modes.
        if (returnVoid) {
          // Check if (IsDifferentiableType(PVDTy))
          // FIXME: We can't use std::find(DVI.begin(), DVI.end()) because the
          // operator== considers params and intervals as different entities and
          // breaks the hessian tests. We should implement more robust checks in
          // DiffInputVarInfo to check if this is a variable we differentiate
          // wrt.
          for (const ValueDecl* param : diffParams)
            if (utils::IsSameParam(param, FD->getParamDecl(i)))
              FnTypes.push_back(
                  utils::GetParameterDerivativeType(S, mode, PVDTy));
        } else if (mode == DiffMode::reverse_mode_forward_pass ||
                   utils::IsDifferentiableType(PVDTy)) {
          QualType dPVDTy = utils::GetParameterDerivativeType(S, mode, PVDTy);
          if (AdjointRefersIntoArg && dPVDTy->isReferenceType() &&
              dPVDTy.getNonReferenceType().isConstQualified()) {
            QualType NonConst = dPVDTy.getNonReferenceType();
            NonConst.removeLocalConst();
            dPVDTy = dPVDTy->isLValueReferenceType()
                         ? C.getLValueReferenceType(NonConst)
                         : C.getRValueReferenceType(NonConst);
          }
          FnTypes.push_back(dPVDTy);
        }
      }

      // First, as a constructor's clad::Tag is; after the object, when it is
      // a parameter.
      if (TakesTemplateTags(mode)) {
        llvm::SmallVector<QualType, 2> Tags;
        GetTemplateTagTypes(S, FD, Tags);
        FnTypes.insert(FnTypes.begin(), Tags.begin(), Tags.end());
      }

      if (forCustomDerv && !thisTy.isNull()) {
        FnTypes.insert(FnTypes.begin(), thisTy);
        EPI.TypeQuals.removeConst();
      }

      if (mode == DiffMode::reverse_mode_forward_pass) {
        if (isa<CXXConversionDecl>(FD) || isa<CXXConstructorDecl>(FD)) {
          QualType typeTag = utils::GetCladTagOfType(S, oRetTy);
          FnTypes.insert(FnTypes.begin(), typeTag);
        }

        if (shouldUseRestoreTracker) {
          QualType trackerTy = GetRestoreTrackerType(S);
          trackerTy = C.getLValueReferenceType(trackerTy);
          FnTypes.push_back(trackerTy);
        }
      }

      if (isForErrorEstimation)
        FnTypes.push_back(C.getLValueReferenceType(C.DoubleTy));

      return C.getFunctionType(dRetTy, FnTypes, EPI);
    }

    QualType GetCladTagOfType(Sema& S, QualType T) {
      clang::TemplateDecl* CladTag =
          utils::LookupTemplateDeclInCladNamespace(S, "Tag");
      // Fully qualify the type, as for the variables clad declares: the tag
      // may be used outside the scope that declares the type.
      return utils::InstantiateTemplate(S, CladTag,
                                        {utils::makeTypeReadable(S, T)});
    }

    Expr* BuildDefaultConstructExpr(Sema& S, QualType T) {
      SourceLocation Loc = utils::GetValidSLoc(S);
      return S
          .BuildCXXTypeConstructExpr(
              S.getASTContext().getTrivialTypeSourceInfo(T, Loc), Loc,
              MultiExprArg{}, Loc,
              /*ListInitialization=*/false)
          .get();
    }

    Expr* GetCladTagExpr(Sema& S, QualType T) {
      return BuildDefaultConstructExpr(S, utils::GetCladTagOfType(S, T));
    }

    bool TakesTemplateTags(DiffMode Mode) {
      return Mode == DiffMode::pushforward || Mode == DiffMode::pullback ||
             Mode == DiffMode::vector_pushforward ||
             Mode == DiffMode::reverse_mode_forward_pass;
    }

    ParmVarDecl* GetSelfParam(FunctionDecl* Derivative,
                              const FunctionDecl* Primal) {
      // Decide from the derivative itself rather than from the request: this
      // runs for every statement clad copies and must stay cheap. A
      // derivative of a member function that is not a member takes `self`.
      const auto* MD = dyn_cast<CXXMethodDecl>(Primal);
      if (!MD || !MD->isInstance() || isa<CXXConstructorDecl>(MD) ||
          isa<CXXMethodDecl>(Derivative) || Derivative->param_empty())
        return nullptr;
      return Derivative->getParamDecl(0);
    }

    /// Whether argument \p I of \p Args is what the default argument of its
    /// parameter in \p FTD gives, the arguments before it as they are.
    static bool IsDefaultArgument(Sema& S, const FunctionTemplateDecl* FTD,
                                  unsigned I,
                                  llvm::ArrayRef<TemplateArgument> Args) {
      // A default that does not substitute was not what the call used.
      Sema::SFINAETrap Trap(S);
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      auto* TD = const_cast<FunctionTemplateDecl*>(FTD);
      TemplateArgument Default =
          clad_compat::SubstDefaultTemplateArgument(
              S, TD, TD->getTemplateParameters()->getParam(I),
              Args.take_front(I))
              .getArgument();
      const TemplateArgument& Arg = Args[I];
      if (Trap.hasErrorOccurred() || Default.isNull())
        return false;
      ASTContext& C = S.getASTContext();
      if (Default.getKind() == TemplateArgument::Type)
        return Arg.getKind() == TemplateArgument::Type &&
               C.hasSameType(Default.getAsType(), Arg.getAsType());
      if (Default.getKind() == TemplateArgument::Expression &&
          Arg.getKind() == TemplateArgument::Integral) {
        Expr::EvalResult R;
        return Default.getAsExpr()->EvaluateAsInt(R, C) &&
               llvm::APSInt::isSameValue(R.Val.getInt(), Arg.getAsIntegral());
      }
      return Default.structurallyEquals(Arg);
    }

    /// Whether \p Args, read back as the arguments of a call to the template of
    /// \p FD, deduce its template arguments at all: the parameters of the type
    /// of one template parameter, or of a pointer to it, take it from their
    /// arguments as written, without the conversions Sema added, which must
    /// agree, as 1 and x in `maxOf<double>(1, x)` do not. An argument that
    /// deduces another specialization on its own, as 1 for a `T d_y`, still
    /// compiles and is left as it is. A forwarding reference or a pack
    /// deduces what it was given.
    static bool ArgumentsDeduceSpecialization(const FunctionDecl* FD,
                                              llvm::ArrayRef<Expr*> Args) {
      const FunctionDecl* Pattern =
          FD->getPrimaryTemplate()->getTemplatedDecl();
      const TemplateArgumentList* TAL = FD->getTemplateSpecializationArgs();
      unsigned N = std::min<unsigned>(Pattern->getNumParams(), Args.size());
      llvm::SmallVector<QualType, 4> Seen(TAL->size());
      for (unsigned I = 0; I < N; ++I) {
        QualType PT = Pattern->getParamDecl(I)->getType();
        // A braced list deduces nothing ([temp.deduct.call]/1).
        if (PT->isRValueReferenceType() ||
            isa<InitListExpr>(Args[I]->IgnoreImplicit()))
          continue;
        QualType ArgT = Args[I]->IgnoreImpCasts()->getType();
        // A `T*` takes T from the pointee of its argument, as for `&_r1`.
        PT = PT.getNonReferenceType();
        while (PT->isPointerType() && ArgT->isPointerType()) {
          PT = PT->getPointeeType();
          ArgT = ArgT->getPointeeType();
        }
        const auto* TTP = PT->getAs<TemplateTypeParmType>();
        if (!TTP || TTP->getDepth() != 0 || TTP->isParameterPack() ||
            TTP->getIndex() >= TAL->size())
          continue;
        const TemplateArgument& TA = TAL->get(TTP->getIndex());
        if (TA.getKind() != TemplateArgument::Type || ArgT->isArrayType() ||
            ArgT->isFunctionType())
          continue;
        QualType& First = Seen[TTP->getIndex()];
        if (First.isNull())
          First = ArgT;
        else if (First.getCanonicalType().getUnqualifiedType() !=
                 ArgT.getCanonicalType().getUnqualifiedType())
          return false;
      }
      return true;
    }

    llvm::ArrayRef<TemplateArgument>
    GetWrittenTemplateArgs(Sema& S, const FunctionDecl* FD,
                           llvm::ArrayRef<Expr*> CallArgs) {
      const FunctionTemplateDecl* FTD = FD->getPrimaryTemplate();
      if (!FTD || FD->isOverloadedOperator() || isa<CXXConversionDecl>(FD))
        return {};
      llvm::ArrayRef<TemplateArgument> All =
          FD->getTemplateSpecializationArgs()->asArray();
      llvm::SmallBitVector Deduced;
      if (ArgumentsDeduceSpecialization(FD, CallArgs))
        Sema::MarkDeducedTemplateParameters(S.getASTContext(), FTD, Deduced);
      Deduced.resize(All.size());
      unsigned N = All.size();
      while (N && (Deduced[N - 1] || IsDefaultArgument(S, FTD, N - 1, All)))
        --N;
      return All.take_front(N);
    }

    void AddTemplateArgs(Sema& S, llvm::ArrayRef<TemplateArgument> Args,
                         TemplateArgumentListInfo& TALI) {
      SourceLocation Loc = TALI.getLAngleLoc();
      for (const TemplateArgument& TA : Args)
        for (const TemplateArgument& Elt :
             TA.getKind() == TemplateArgument::Pack
                 ? TA.pack_elements()
                 : llvm::ArrayRef<TemplateArgument>(TA))
          TALI.addArgument(S.getTrivialTemplateArgumentLoc(
              Elt, Elt.getNonTypeTemplateArgumentType(), Loc));
    }

    /// std::integral_constant\<T, V\> for the value \p Arg.
    static QualType
    GetIntegralConstantType(Sema& S, const TemplateArgument& Arg, QualType T) {
      ASTContext& C = S.getASTContext();
      NamespaceDecl* Std = S.getStdNamespace();
      if (!Std)
        return {};
      LookupResult R(S, &C.Idents.get("integral_constant"), noLoc,
                     Sema::LookupOrdinaryName);
      S.LookupQualifiedName(R, Std);
      auto* TD = R.getAsSingle<ClassTemplateDecl>();
      if (!TD)
        return {};
      SourceLocation Loc = GetValidSLoc(S);
      TemplateArgumentListInfo TLI(Loc, Loc);
      TLI.addArgument(TemplateArgumentLoc(TemplateArgument(T),
                                          C.getTrivialTypeSourceInfo(T)));
      // Already converted, as a specialization's arguments are: Sema takes it
      // as it is.
      TLI.addArgument(S.getTrivialTemplateArgumentLoc(Arg, T, Loc));
      QualType TT =
          clad_compat::CheckTemplateIdType(S, TemplateName(TD), Loc, TLI);
      CXXScopeSpec CSS;
      CSS.Extend(C, Std, Loc, Loc);
      return clad_compat::getElaboratedType(
          C, clad_compat::ElaboratedTypeKeyword_None, CSS.getScopeRep(), TT);
    }

    bool GetTemplateTagTypes(Sema& S, const FunctionDecl* FD,
                             llvm::SmallVectorImpl<QualType>& Tags) {
      const FunctionTemplateDecl* FTD = FD->getPrimaryTemplate();
      if (!FTD)
        return true;
      bool Complete = true;
      ASTContext& C = S.getASTContext();
      llvm::SmallBitVector Deduced;
      Sema::MarkDeducedTemplateParameters(C, FTD, Deduced);
      const TemplateArgumentList* Args = FD->getTemplateSpecializationArgs();
      auto AddTag = [&](const TemplateArgument& Arg) {
        switch (Arg.getKind()) {
        case TemplateArgument::Type:
          Tags.push_back(GetCladTagOfType(S, Arg.getAsType()));
          break;
        case TemplateArgument::Integral:
          Tags.push_back(
              GetIntegralConstantType(S, Arg, Arg.getIntegralType()));
          break;
        case TemplateArgument::NullPtr:
          Tags.push_back(GetIntegralConstantType(S, Arg, Arg.getNullPtrType()));
          break;
        case TemplateArgument::Declaration:
          Tags.push_back(
              GetIntegralConstantType(S, Arg, Arg.getParamTypeForDecl()));
          break;
        default:
          Complete = false;
          break;
        }
      };
      for (unsigned I = 0, E = Args->size(); I != E; ++I) {
        const TemplateArgument& Arg = Args->get(I);
        if (Deduced[I] || IsDefaultArgument(S, FTD, I, Args->asArray()))
          continue;
        if (Arg.getKind() == TemplateArgument::Pack)
          for (const TemplateArgument& Elt : Arg.pack_elements())
            AddTag(Elt);
        else
          AddTag(Arg);
      }
      if (llvm::is_contained(Tags, QualType()))
        Complete = false;
      Tags.erase(std::remove_if(Tags.begin(), Tags.end(),
                                [](QualType T) { return T.isNull(); }),
                 Tags.end());
      return Complete;
    }

    bool canUsePushforwardInRevMode(const FunctionDecl* FD,
                                    const CallExpr* CE) {
      return FD->getNumParams() == 1 && utils::IsRealFunction(FD, CE);
    }

    QualType GetSignatureReturnType(Sema& S, const FunctionDecl* FD) {
      QualType T = FD->getReturnType();
      if (FD->getDeclaredReturnType()->getContainedDeducedType())
        T = makeTypeReadable(S, T);
      return T;
    }

    QualType makeTypeReadable(Sema& S, QualType Ty, const DeclContext* Within) {
      ASTContext& C = S.getASTContext();
      // A non-type template argument of enumeration type substituted from a
      // template's parameter is the expression clang built for it, a cast to
      // the enumeration's unqualified name: `Mat<double, 2, (Order)1>`, which
      // reads as nothing outside the enumeration's namespace. The canonical
      // type names its enumerator, `Mat<double, 2, lib::Order::F>`.
      class SubstitutedEnumArg
          : public RecursiveASTVisitor<SubstitutedEnumArg> {
      public:
        bool Found = false;
        bool
        VisitSubstNonTypeTemplateParmExpr(SubstNonTypeTemplateParmExpr* E) {
          Found = E->getType()->isEnumeralType();
          return !Found;
        }
      } Finder;
      Finder.TraverseType(Ty);
      // An alias declared inside a function other than Within is only seen
      // in that function's body.
      class LocalAlias : public RecursiveASTVisitor<LocalAlias> {
        const DeclContext* m_Within;

      public:
        explicit LocalAlias(const DeclContext* Within) : m_Within(Within) {}
        bool Found = false;
        bool VisitTypedefType(TypedefType* TT) {
          const DeclContext* DC = TT->getDecl()->getDeclContext();
          Found =
              DC->isFunctionOrMethod() && !(m_Within && m_Within->Encloses(DC));
          return !Found;
        }
      } Local(Within);
      Local.TraverseType(Ty);
      if (Finder.Found || Local.Found)
        Ty = Ty.getCanonicalType();
      QualType retTy = clad_compat::getFullyQualifiedType(C, Ty);

      // FIXME: Add a type visitor which can fold stl-specific idioms such as
      // X::value_type, X::size_type.
      // FIXME: Drop the default arguments such as std::allocator.
      return retTy;
    }

    QualType replaceStdInitListWithCladArray(Sema& S, QualType origTy) {
      QualType T = origTy.getNonReferenceType();
      QualType elemType;
      if (!S.isStdInitializerList(utils::GetValueType(T), &elemType))
        return origTy;
      T = utils::GetCladArrayOfType(S, elemType);
      if (origTy->isLValueReferenceType())
        return S.getASTContext().getLValueReferenceType(T);
      return T;
    }

    static bool isInjectiveE(const clang::Expr* E) {
      class InjectiveCheckerExpr
          : public clang::RecursiveASTVisitor<InjectiveCheckerExpr> {
        struct IdxNode {
          struct ExprOrBinOp {
            const clang::DeclRefExpr* m_E = nullptr;
            clang::BinaryOperatorKind m_Opcode;
            enum class Kind { Expr, Opcode } m_Kind;

            ExprOrBinOp(const clang::DeclRefExpr* E)
                : m_E(E), m_Kind(Kind::Expr) {}
            ExprOrBinOp(clang::BinaryOperatorKind op)
                : m_Opcode(op), m_Kind(Kind::Opcode) {}

            [[nodiscard]] bool isExpr() const { return m_Kind == Kind::Expr; }
            [[nodiscard]] bool isOpcode() const {
              return m_Kind == Kind::Opcode;
            }
          };

          ExprOrBinOp Node;
          std::unique_ptr<IdxNode> left;
          std::unique_ptr<IdxNode> right;

          IdxNode(ExprOrBinOp N) : Node(N) {}
        };
        std::unique_ptr<IdxNode> m_Root;
        IdxNode* m_ParentNode = nullptr;

        enum class side { left, right } m_Side;

      public:
        InjectiveCheckerExpr() = default;
        /// This function recursively checks whether a given pattern matches the
        /// previously computed graph. It uses a fairly standard graph
        /// comparison algorithm.
        bool comparePatternToTree(const IdxNode* current,
                                  const std::vector<std::string>& patternIdx,
                                  size_t i = 1) {
          // If current is not initialized and child is empty or does not exist,
          // we have a match.
          if (!current && (i >= patternIdx.size() || patternIdx[i].empty()))
            return true;

          if (!current || i >= patternIdx.size() || patternIdx[i].empty())
            return false;

          const std::string& expected = patternIdx[i];

          if (current->Node.isOpcode()) {
            std::string actualOp =
                clang::BinaryOperator::getOpcodeStr(current->Node.m_Opcode)
                    .str();
            if (actualOp != expected)
              return false;
          } else if (current->Node.isExpr()) {
            std::string actualName =
                current->Node.m_E->getNameInfo().getAsString();
            if (actualName != expected)
              return false;
          }

          bool sameOrder =
              comparePatternToTree(current->left.get(), patternIdx, 2 * i) &&
              comparePatternToTree(current->right.get(), patternIdx, 2 * i + 1);

          if (sameOrder)
            return true;
          // Here we account for a sub-tree rotation wrt to the current node. If
          // there is no match at this point, we compare a pattern to a graph
          // with the rotation.
          return comparePatternToTree(current->left.get(), patternIdx,
                                      2 * i + 1) &&
                 comparePatternToTree(current->right.get(), patternIdx, 2 * i);
        }

        bool isInjectiveIdx(const clang::Expr* E) {
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          TraverseStmt(const_cast<clang::Expr*>(E));
          std::vector<std::string> pattern = {"", "+", "threadIdx", "*",
                                              "", "",  "blockIdx",  "blockDim"};
          return comparePatternToTree(m_Root.get(), pattern);
        }

        bool TraverseBinaryOperator(clang::BinaryOperator* BinOp) {
          const auto opCode = BinOp->getOpcode();
          if (opCode == BO_Add || opCode == BO_Mul) {
            std::unique_ptr<IdxNode> curr = std::make_unique<IdxNode>(opCode);
            IdxNode* currPtr = nullptr;

            if (!m_Root) {
              m_Root = std::move(curr);
              currPtr = m_Root.get();
            } else {
              currPtr = curr.get();

              if (m_Side == side::left)
                m_ParentNode->left = std::move(curr);

              if (m_Side == side::right)
                m_ParentNode->right = std::move(curr);
            }

            Expr* L = BinOp->getLHS();
            Expr* R = BinOp->getRHS();

            m_ParentNode = currPtr;
            m_Side = side::left;
            TraverseStmt(L);
            m_ParentNode = currPtr;

            m_Side = side::right;
            TraverseStmt(R);
          }
          return true;
        }

        bool TraverseDeclRefExpr(clang::DeclRefExpr* DRE) {
          std::unique_ptr<IdxNode> curr = std::make_unique<IdxNode>(DRE);

          if (m_ParentNode) {
            if (m_Side == side::left)
              m_ParentNode->left = std::move(curr);

            if (m_Side == side::right)
              m_ParentNode->right = std::move(curr);
          }
          return true;
        }

      } checker;
      return checker.isInjectiveIdx(E);
    }
    /// Checks if a variable is changed before a certain usage.
    ///
    /// \param[in] ADC
    /// \param[in] idxVD VarDecl of a variable we check for the liveness.
    /// \param[in] stopE endpoint of the traversal(usage of a variable), we are
    /// only interested in what is before this Expr. \returns whether a given
    /// variable is modified after initialization before certain use.
    static bool isLiveIdx(clang::AnalysisDeclContext* ADC,
                          clang::VarDecl* idxVD, const clang::Expr* stopE) {
      class LiveIdxChecker : public RecursiveASTVisitor<LiveIdxChecker> {
        clang::AnalysisDeclContext* m_ADC;
        clang::VarDecl* m_idxVD;
        const clang::Expr* m_stopE;
        bool m_isLive = true;
        bool m_Modifying = false;

      public:
        LiveIdxChecker(clang::AnalysisDeclContext* ADC, clang::VarDecl* idxVD,
                       const clang::Expr* stopE)
            : m_ADC(ADC), m_idxVD(idxVD), m_stopE(stopE) {}

        bool isLiveE() {
          for (auto* block : *m_ADC->getCFG()) {
            for (const clang::CFGElement& Element : *block) {
              if (Element.getKind() == clang::CFGElement::Statement) {
                const clang::Stmt* S =
                    Element.castAs<clang::CFGStmt>().getStmt();
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
                if (!TraverseStmt(const_cast<clang::Stmt*>(S)))
                  return m_isLive;
              }
            }
          }
          return m_isLive;
        }

        bool TraverseBinaryOperator(clang::BinaryOperator* BinOp) {
          Expr* L = BinOp->getLHS();
          Expr* R = BinOp->getRHS();

          if (BinOp->isAssignmentOp()) {
            m_Modifying = true;
            TraverseStmt(L);
            m_Modifying = false;
            TraverseStmt(R);
          }
          return true;
        }

        bool TraverseUnaryOperator(clang::UnaryOperator* UnOp) {
          const auto opCode = UnOp->getOpcode();
          Expr* E = UnOp->getSubExpr();
          if (opCode == UO_PostInc || opCode == UO_PostDec ||
              opCode == UO_PreInc || opCode == UO_PreDec) {
            m_Modifying = true;
            TraverseStmt(E);
            m_Modifying = false;
          }
          return true;
        }

        bool TraverseArraySubscriptExpr(clang::ArraySubscriptExpr* ASE) {
          m_Modifying = false;
          TraverseStmt(ASE->getIdx());
          return true;
        }

        bool TraverseDeclRefExpr(clang::DeclRefExpr* DRE) {
          if (DRE == m_stopE)
            return false;
          if (auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
            if (m_Modifying && VD->getName() == m_idxVD->getName()) {
              m_isLive = false;
              return false;
            }
          }
          return true;
        }
      } checker(ADC, idxVD, stopE->IgnoreImplicit());

      return checker.isLiveE();
    }

    bool isInjective(const clang::Expr* E, clang::AnalysisDeclContext* ADC) {
      class InjectiveChecker
          : public clang::RecursiveASTVisitor<InjectiveChecker> {
        clang::AnalysisDeclContext* m_ADC;
        const clang::Expr* m_E;

      public:
        InjectiveChecker(clang::AnalysisDeclContext* ADC, const clang::Expr* E)
            : m_ADC(ADC), m_E(E) {}

        bool isInjectiveIdx(const clang::Expr* E) {
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          return TraverseStmt(const_cast<clang::Expr*>(E));
        }

        bool TraverseBinaryOperator(clang::BinaryOperator* BinOp) {
          const auto opCode = BinOp->getOpcode();
          Expr* L = BinOp->getLHS();
          Expr* R = BinOp->getRHS();

          if (opCode == BO_Add || opCode == BO_Mul) {
            Expr::EvalResult dummy;

            bool isConstL =
                L->EvaluateAsConstantExpr(dummy, m_ADC->getASTContext());
            bool isConstR =
                R->EvaluateAsConstantExpr(dummy, m_ADC->getASTContext());

            if (isConstL && isConstR)
              return false;

            if (!isConstL && isConstR)
              return TraverseStmt(L);

            if (!isConstL && !isConstR)
              return isInjectiveE(BinOp);

            if (!isConstR)
              return TraverseStmt(R);
          }
          return false;
        }

        bool TraverseDeclRefExpr(clang::DeclRefExpr* DRE) {
          if (auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
            if (auto* init = VD->getInit())
              return isInjectiveE(init->IgnoreImpCasts()) &&
                     isLiveIdx(m_ADC, VD, m_E);
          return false;
        }

        bool TraverseIntegerLiteral(clang::IntegerLiteral* IL) { return false; }

      } checker(ADC, E);

      return checker.isInjectiveIdx(E);
    }

    bool hasUnusedReturnValue(ASTContext& C, const clang::CallExpr* CE) {
      const Expr* E = CE;
      do {
        const auto& parents = C.getParents(*E);
        // The parent map is built once, the first time it is asked for, so a
        // call in a body that came into being after that -- one clad
        // generated, or a template instantiated for a custom derivative --
        // has no entry. Treat its value as used.
        if (parents.empty())
          return false;
        assert(parents.size() == 1 && "One parent stmt is expected.");
        const Stmt* S = parents[0].get<Stmt>();
        // If the parent is a Stmt but not an Expr, then the result is not used.
        if (!S)
          return false;
        // A call returned directly is still consumed by the enclosing
        // function, including its value and adjoint in reverse_forw mode.
        if (isa<ReturnStmt>(S))
          return false;
        E = dyn_cast<Expr>(S);
        if (!E)
          return true;
        // If we're dealing with an implicit expr (e.g. ExprWithCleanups),
        // go up to get more information.
      } while (E->IgnoreImplicit() != E);
      return false;
    }
    bool isCUDABuiltinVariable(const clang::Expr* E,
                               const clang::ASTContext& Context) {
      if (const auto* DRE = clang::dyn_cast<clang::DeclRefExpr>(E)) {
        const clang::ValueDecl* VD = DRE->getDecl();
        const clang::IdentifierInfo* II = VD->getIdentifier();
        if (!II)
          return false;
        llvm::StringRef Name = II->getName();

        if (Name == "threadIdx" || Name == "blockIdx" || Name == "blockDim" ||
            Name == "gridDim") {
          const clang::SourceManager& SM = Context.getSourceManager();
          return SM.isInSystemHeader(VD->getLocation());
        }
      }
      return false;
    }

    /// Called in ShouldRecompute. In CUDA, to access a current thread/block id
    /// we use functions that do not change the state of any variable, since no
    /// point to store the value.
    static bool isCUDABuiltInIndex(const Expr* E) {
      const clang::Expr* B = E->IgnoreImplicit();
      if (const auto* pseudoE = llvm::dyn_cast<PseudoObjectExpr>(B)) {
        if (const auto* opaqueE =
                llvm::dyn_cast<OpaqueValueExpr>(pseudoE->getSemanticExpr(0))) {
          const Expr* innerE = opaqueE->getSourceExpr()->IgnoreImplicit();
          QualType innerT = innerE->getType();
          if (innerT.isConstQualified())
            return true;
        }
      }
      return false;
    }

    /// Whether the type \p TL spells out refers to a variable or a parameter
    /// of a function, as `std::conditional<wide, double, float>::type` does
    /// to a local `wide`.
    static bool namesLocalVar(TypeLoc TL) {
      struct Finder : RecursiveASTVisitor<Finder> {
        bool Found = false;
        bool VisitDeclRefExpr(DeclRefExpr* DRE) {
          if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
            Found |= VD->isLocalVarDeclOrParm();
          return !Found;
        }
      } F;
      F.TraverseTypeLoc(TL);
      return F.Found;
    }

    TypedefNameDecl* BuildTypedefNameDecl(ASTContext& C, DeclContext* DC,
                                          SourceLocation StartLoc,
                                          SourceLocation IdLoc,
                                          const TypedefNameDecl* TND) {
      TypeSourceInfo* TSI = TND->getTypeSourceInfo();
      // A type written with a local of the original function would refer to it
      // from the derivative. The type it stands for refers to nothing local.
      if (TSI && namesLocalVar(TSI->getTypeLoc()))
        TSI = C.getTrivialTypeSourceInfo(
            TND->getUnderlyingType().getCanonicalType(), IdLoc);
      if (isa<TypeAliasDecl>(TND))
        return TypeAliasDecl::Create(C, DC, StartLoc, IdLoc,
                                     TND->getIdentifier(), TSI);
      return TypedefDecl::Create(C, DC, StartLoc, IdLoc, TND->getIdentifier(),
                                 TSI);
    }

    Expr* BuildEnzymeActivityMarkerRef(Sema& semaRef, llvm::StringRef name) {
      ASTContext& C = semaRef.getASTContext();
      DeclarationName DN = &C.Idents.get(name);
      LookupResult R(semaRef, DN, noLoc, Sema::LookupOrdinaryName);
      semaRef.LookupName(R, semaRef.TUScope, /*AllowBuiltinCreation=*/false);
      auto* VD = R.getAsSingle<VarDecl>();
      // EnzymeBuiltins.h declares the markers and Differentiator.h includes
      // it, so a request that reached here has them in scope.
      assert(VD && "Enzyme activity marker is not declared");
      return semaRef.BuildDeclRefExpr(VD, VD->getType(), VK_LValue, noLoc);
    }

    bool ShouldRecompute(const Expr* E, const ASTContext& C) {
      // Reading `v[i]` again costs what reading `a[i]` does.
      if (isPureElementAccess(E->IgnoreParenImpCasts(), C)) {
        llvm::ArrayRef<const Expr*> Indices;
        const Expr* Obj =
            splitMethodCall(cast<CallExpr>(E->IgnoreParenImpCasts()), Indices);
        auto Recompute = [&C](const Expr* A) { return ShouldRecompute(A, C); };
        return Recompute(Obj) && llvm::all_of(Indices, Recompute);
      }
      return !(utils::ContainsFunctionCalls(E) || E->HasSideEffects(C)) ||
             isCUDABuiltInIndex(E);
    }

    bool namesVar(const Stmt* S,
                  llvm::function_ref<bool(const VarDecl*)> Match) {
      class Finder : public RecursiveASTVisitor<Finder> {
        llvm::function_ref<bool(const VarDecl*)> m_Match;

      public:
        bool Found = false;
        explicit Finder(llvm::function_ref<bool(const VarDecl*)> Match)
            : m_Match(Match) {}
        [[nodiscard]] bool shouldVisitImplicitCode() const { return true; }
        bool VisitDeclRefExpr(DeclRefExpr* DRE) {
          if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
            Found = m_Match(VD);
          return !Found;
        }
      } F(Match);
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      F.TraverseStmt(const_cast<Stmt*>(S));
      return F.Found;
    }

    void collectWrittenVars(Stmt* S, std::set<const VarDecl*>& Written) {
      class WrittenVarCollector
          : public RecursiveASTVisitor<WrittenVarCollector> {
        std::set<const VarDecl*>* m_Written;

        void mark(const Expr* E) {
          // A member is part of the object it is taken of, and so is an
          // element of a member array: `m.a[0] *= k` writes `m`. One reached
          // through a pointer is not. An element of an array variable is
          // left to the extents the loop analyses track for it.
          while (true) {
            E = E->IgnoreParenImpCasts();
            if (const auto* ME = dyn_cast<MemberExpr>(E)) {
              if (ME->isArrow())
                return;
              E = ME->getBase();
            } else if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
              const Expr* Base = ASE->getBase()->IgnoreParenImpCasts();
              if (!Base->getType()->isArrayType() || !isa<MemberExpr>(Base))
                return;
              E = Base;
            } else {
              break;
            }
          }
          if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
            if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
              m_Written->insert(VD);
        }

        /// Marks the arguments \p Callee may write. A parameter type is what
        /// says so, and where there is none to consult -- an indirect call --
        /// every argument counts as written.
        void markByRefArgs(const FunctionDecl* Callee,
                           llvm::ArrayRef<Expr*> Args) {
          for (unsigned i = 0, e = Args.size(); i != e; ++i) {
            if (Callee) {
              // Past the last parameter the argument is a variadic one, and
              // `...` takes its arguments by value, so printf("%d", i) leaves
              // i alone. Passing it for writing reads as printf("%d", &i),
              // where the address is what the callee gets and taking it is
              // already a write.
              if (i >= Callee->getNumParams())
                continue;
              QualType T = Callee->getParamDecl(i)->getType();
              if (!T->isLValueReferenceType() ||
                  T.getNonReferenceType().isConstQualified())
                continue;
            }
            mark(Args[i]);
          }
        }

      public:
        explicit WrittenVarCollector(std::set<const VarDecl*>& Written)
            : m_Written(&Written) {}

        bool VisitBinaryOperator(BinaryOperator* BO) {
          if (BO->isAssignmentOp())
            mark(BO->getLHS());
          return true;
        }

        bool VisitUnaryOperator(UnaryOperator* UO) {
          // A taken address is a write that can happen anywhere later.
          if (UO->isIncrementDecrementOp() || UO->getOpcode() == UO_AddrOf)
            mark(UO->getSubExpr());
          return true;
        }

        bool VisitCallExpr(CallExpr* CE) {
          const FunctionDecl* FD = CE->getDirectCallee();
          // An overloaded operator passes its object as argument zero, so the
          // arguments sit one ahead of the parameters when it is a member.
          unsigned Offset = isa<CXXOperatorCallExpr>(CE) &&
                            isa_and_nonnull<CXXMethodDecl>(FD);
          llvm::ArrayRef<Expr*> Args(CE->getArgs(), CE->getNumArgs());
          markByRefArgs(FD, Args.drop_front(Offset));
          // A method that is not const may write the object it is called on.
          const auto* MD = dyn_cast_or_null<CXXMethodDecl>(FD);
          if (MD && MD->isInstance() && !MD->isConst()) {
            if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
              mark(MCE->getImplicitObjectArgument());
            else if (Offset)
              mark(Args.front());
          }
          return true;
        }

        bool VisitCXXConstructExpr(CXXConstructExpr* CE) {
          markByRefArgs(CE->getConstructor(),
                        llvm::ArrayRef<Expr*>(CE->getArgs(), CE->getNumArgs()));
          return true;
        }

        /// `int& r = i;` lets every later write to `r` write `i`, which no
        /// visit above sees under `i`'s name.
        bool VisitVarDecl(VarDecl* VD) {
          QualType T = VD->getType();
          if (VD->getInit() && T->isReferenceType() &&
              !T.getNonReferenceType().isConstQualified())
            mark(VD->getInit());
          return true;
        }
      };
      WrittenVarCollector Collector(Written);
      Collector.TraverseStmt(S);
    }
  } // namespace utils
} // namespace clad
