import math
import numpy as np
import os


def interpolate(xf1, yf1, xf2, yf2, mixt):  # 中間翼型を生成
    """
    2つの翼型を混合し、結果の翼型座標と幾何パラメータを返す関数。
    xf1, yf1: 翼型1の座標リスト
    xf2, yf2: 翼型2の座標リスト
    mixt: 混合比率 (0.0 ~ 1.0)
    戻り値: xb, yb, nb (混合後の翼型座標リストと点数)
    """

    # --- 入力データをNumPy配列に変換 ---
    x1 = np.asarray(xf1, dtype=np.float64)
    y1 = np.asarray(yf1, dtype=np.float64)
    n1 = len(x1)
    x2 = np.asarray(xf2, dtype=np.float64)
    y2 = np.asarray(yf2, dtype=np.float64)
    n2 = len(x2)

    # --- 翼型1の処理 ---
    s1 = scalc(x1, y1)
    xp1 = segspld(x1, s1, -999.0, -999.0)
    yp1 = segspld(y1, s1, -999.0, -999.0)
    sleint1 = lefind(x1, xp1, y1, yp1, s1)

    # --- 翼型2の処理 ---
    s2 = scalc(x2, y2)
    xp2 = segspld(x2, s2, -999.0, -999.0)
    yp2 = segspld(y2, s2, -999.0, -999.0)
    sleint2 = lefind(x2, xp2, y2, yp2, s2)

    # --- 補間（混合）の実行 ---
    # 結果は xb, yb に格納され、nb に点数が設定される
    xb, yb = inter(
        x1, xp1, y1, yp1, s1, n1, sleint1,
        x2, xp2, y2, yp2, s2, n2, sleint2,
        mixt
    )

    return xb, yb


def scalc(x, y):
    """
    2次元点列 (x, y) の弧長 s を計算する。
    x, y は NumPy 配列を想定。
    """
    # 各点間の差分を計算 (dx[i] = x[i+1] - x[i])
    dx = np.diff(x)

    dy = np.diff(y)

    # 各区間の長さを計算
    ds = np.sqrt(dx**2 + dy**2)

    # 累積和をとって弧長 s を計算。初期点 s[0]=0 を追加
    s = np.concatenate(([0.0], np.cumsum(ds)))

    return s


def segspld(x, s, xs1=-999.0, xs2=-999.0):
    """
    x(s) のスプライン補間を行う。重複する s の値でセグメント分割する。
    戻り値は微係数 xs の配列。
    """
    n = len(s)
    xs = np.zeros(n)  # 結果を格納する配列

    # エラーチェック (Pythonのインデックスは0から)
    if s[0] == s[1]:
        raise ValueError("segspld: first input point duplicated")
    if s[n-1] == s[n-2]:
        raise ValueError("segspld: last input point duplicated")

    iseg0 = 0  # 現在のセグメントの開始インデックス

    # セグメントの区切りを探すループ
    # C++のループは iseg=2 から n-2 まで (1始まり)。
    # Pythonではインデックス 1 から n-3 までをチェックし、
    # s[i] == s[i+1] なら i がセグメントの終端。
    for i in range(1, n - 1):
        if s[i] == s[i+1]:
            # セグメントが見つかったら、その部分配列に対して splind を呼ぶ
            # スライス [iseg0 : i+1] は iseg0 から i までの要素を含む
            xs[iseg0: i+1] = splind(x[iseg0: i+1], s[iseg0: i+1], xs1, xs2)

            # 次のセグメントの開始位置を更新
            iseg0 = i + 1

    # 最後のセグメントを処理
    xs[iseg0: n] = splind(x[iseg0: n], s[iseg0: n], xs1, xs2)

    return xs


def splind(x, s, xs1=-999.0, xs2=-999.0):
    """
    x(s) のスプライン補間係数（各点の微係数 dx/ds）を計算する。
    修正版 trisol に合わせて b (下対角) と c (上対角) を設定。
    """
    n = len(x)
    a = np.zeros(n)  # 対角
    b = np.zeros(n)  # 下対角 (XFoil仕様)
    c = np.zeros(n)  # 上対角 (XFoil仕様)
    rhs = np.zeros(n)  # 右辺ベクトル

    # --- 中間点の係数設定 ---
    # i行目において、x[i-1]の係数が b[i]、x[i+1]の係数が c[i]
    for i in range(1, n - 1):
        dsm = s[i] - s[i-1]
        dsp = s[i+1] - s[i]
        c[i] = dsp          # 上対角 (i, i+1)
        a[i] = 2.0 * (dsm + dsp)
        b[i] = dsm          # 下対角 (i, i-1)
        rhs[i] = 3.0 * ((x[i+1] - x[i])*dsm/dsp + (x[i] - x[i-1])*dsp/dsm)

    # --- 始点 (i=0) の境界条件 ---
    if xs1 >= 998.0:  # 2次導関数 = 0
        a[0] = 2.0
        c[0] = 1.0  # 上対角
        rhs[0] = 3.0 * (x[1] - x[0]) / (s[1] - s[0])
    elif xs1 <= -998.0:  # 3次導関数 = 0
        a[0] = 1.0
        c[0] = 1.0  # 上対角
        rhs[0] = 2.0 * (x[1] - x[0]) / (s[1] - s[0])
    else:  # 1次導関数指定
        a[0] = 1.0
        c[0] = 0.0
        rhs[0] = xs1

    # --- 終点 (i=n-1) の境界条件 ---
    if xs2 >= 998.0:  # 2次導関数 = 0
        b[n-1] = 1.0  # 下対角
        a[n-1] = 2.0
        rhs[n-1] = 3.0 * (x[n-1] - x[n-2]) / (s[n-1] - s[n-2])
    elif xs2 <= -998.0:  # 3次導関数 = 0
        b[n-1] = 1.0  # 下対角
        a[n-1] = 1.0
        rhs[n-1] = 2.0 * (x[n-1] - x[n-2]) / (s[n-1] - s[n-2])
    else:  # 1次導関数指定
        a[n-1] = 1.0
        b[n-1] = 0.0
        rhs[n-1] = xs2

    if n == 2 and xs1 <= -998.0 and xs2 <= -998.0:
        b[n-1] = 1.0
        a[n-1] = 2.0
        rhs[n-1] = 3.0 * (x[n-1] - x[n-2]) / (s[n-1] - s[n-2])

    # 解く
    xs = trisol(a, b, c, rhs)
    return xs


def trisol(a, b, c, d):
    """
    XFoilのtrisolをPython (0-indexed) に移植。
    a: 対角成分 (size n)
    b: 下対角成分 (size n, b[0]は未使用) -> 行列のイメージに合わせると b[i] は (i, i-1)
    c: 上対角成分 (size n, c[n-1]は未使用) -> 行列のイメージに合わせると c[i] は (i, i+1)
    d: 右辺ベクトル (size n)。解で上書きされて返される。
    """
    n = len(a)
    # Pythonでは入力配列を直接変更しないのがマナーなのでコピーを作成
    # (パフォーマンスが重要な場合は d を直接操作してもよい)
    aa = a.copy()
    cc = c.copy()
    dd = d.copy()

    # 前進消去 (Forward Elimination)
    # C++: for (k=2; k<= kk;k++) -> Python: index 1 to n-1
    for k in range(1, n):
        km = k - 1
        # C++: c[km] = c[km] / a[km]
        cc[km] /= aa[km]
        # C++: d[km] = d[km] / a[km]
        dd[km] /= aa[km]
        # C++: a[k] = a[k] - b[k]*c[km]
        aa[k] -= b[k] * cc[km]
        # C++: d[k] = d[k] - b[k]*d[km]
        dd[k] -= b[k] * dd[km]

    # C++: d[kk] = d[kk]/a[kk] -> Python: 最後の要素
    dd[n-1] /= aa[n-1]

    # 後退代入 (Back Substitution)
    # C++: for(k=kk-1;k>= 1;k--) -> Python: index n-2 down to 0
    for k in range(n - 2, -1, -1):
        # C++: d[k] = d[k] - c[k]*d[k+1]
        dd[k] -= cc[k] * dd[k+1]

    return dd


def lefind(x, xp, y, yp, s):
    """
    前縁のスプラインパラメータ値 sle を見つける。
    x, xp, y, yp, s は NumPy 配列を想定。
    戻り値は sle (見つからなかった場合は初期推定値を返すなど、エラー処理が必要かも)
    """
    n = len(x)

    # 収束判定基準
    dseps = (s[-1] - s[0]) * 0.00001

    # 後縁 (TE) の座標を設定 (始点と終点の中点)
    xte = 0.5 * (x[0] + x[n-1])
    yte = 0.5 * (y[0] + y[n-1])

    # sle の初期推定値を取得
    # C++ループ: i=3 から n-2 まで (1始まりのインデックス)
    # Pythonループ: index 2 から n-3 まで
    found_initial_guess = False
    initial_i = 0
    for i in range(2, n - 2):
        dxte = x[i] - xte
        dyte = y[i] - yte
        dx = x[i+1] - x[i]
        dy = y[i+1] - y[i]
        dotp = dxte * dx + dyte * dy
        if dotp < 0.0:
            initial_i = i
            found_initial_guess = True
            break

    if not found_initial_guess:
        # 初期推定値が見つからなかった場合の処理
        # 例えば配列の中央付近をデフォルトにするなど
        initial_i = n // 2

    sle = s[initial_i]

    # 鋭い前縁のケースをチェック (重複点)
    if initial_i > 0 and s[initial_i] == s[initial_i - 1]:
        print("Warning: Sharp LE detected in lefind")
        return sle  # または適切なエラー処理

    # ニュートン法で正確な sle 値を求める
    for iter_ in range(50):
        # スプライン補間値とその導関数を計算
        xle = seval(sle, x, xp, s)
        yle = seval(sle, y, yp, s)
        dxds = deval(sle, x, xp, s)
        dyds = deval(sle, y, yp, s)
        dxdd = d2val(sle, x, xp, s)
        dydd = d2val(sle, y, yp, s)

        xchord = xle - xte
        ychord = yle - yte

        # 残差: 翼弦線ベクトルと接線ベクトルの内積を0にしたい
        res = xchord * dxds + ychord * dyds
        # 残差の微分 (ニュートン法用)
        ress = dxds * dxds + dyds * dyds + xchord * dxdd + ychord * dydd

        if ress == 0.0:  # ゼロ除算回避
            break

        # ニュートン法の更新量
        dsle = -res / ress

        # 更新量の制限 (発散防止)
        limit = 0.02 * abs(xchord + ychord)  # abs(...)はスカラになるはず
        dsle = max(dsle, -limit)
        dsle = min(dsle, limit)

        sle += dsle

        # 収束判定
        if abs(dsle) < dseps:
            return sle

    # 収束しなかった場合は初期推定値を返す (元のコードの挙動)
    return s[initial_i]


def seval(ss, x, xs, s):
    """
    スプライン補間された x(ss) の値を計算する。
    """
    i = find_interval(ss, s)

    ds = s[i] - s[i-1]
    if ds == 0:
        return x[i]  # ゼロ除算回避（念の為）

    t = (ss - s[i-1]) / ds
    cx1 = ds * xs[i-1] - x[i] + x[i-1]
    cx2 = ds * xs[i] - x[i] + x[i-1]

    svl = t * x[i] + (1.0 - t) * x[i-1] \
        + (t - t*t) * ((1.0 - t) * cx1 - t * cx2)

    return svl


def deval(ss, x, xs, s):
    """
    スプライン補間された dx/ds(ss) の値を計算する。
    """
    i = find_interval(ss, s)

    ds = s[i] - s[i-1]
    if ds == 0:
        return xs[i]  # ゼロ除算回避

    t = (ss - s[i-1]) / ds
    cx1 = ds * xs[i-1] - x[i] + x[i-1]
    cx2 = ds * xs[i] - x[i] + x[i-1]

    dvl = x[i] - x[i-1] + (1.0 - 4.0*t + 3.0*t*t) * cx1 \
        + t * (3.0*t - 2.0) * cx2
    dvl = dvl / ds

    return dvl


def d2val(ss, x, xs, s):
    """
    スプライン補間された d^2x/ds^2(ss) の値を計算する。
    """
    i = find_interval(ss, s)  # gotoループはwhileループと同じ

    ds = s[i] - s[i-1]
    if ds == 0:
        return 0.0  # ゼロ除算回避

    t = (ss - s[i-1]) / ds
    cx1 = ds * xs[i-1] - x[i] + x[i-1]
    cx2 = ds * xs[i] - x[i] + x[i-1]

    dtwoval = (6.0*t - 4.0) * cx1 + (6.0*t - 2.0) * cx2
    dtwoval = dtwoval / (ds * ds)

    return dtwoval


def find_interval(ss, s):
    """
    ss が含まれる区間 [s[i-1], s[i]] のインデックス i を探すヘルパー関数。
    C++の二分探索ロジックを再現 (0-indexed)。
    戻り値 i は、区間の終点のインデックス (1 <= i < n)。
    """
    n = len(s)
    ilow = 0      # C++: 1 -> Python: 0
    i = n - 1     # C++: n -> Python: n-1 (最後の要素のインデックス)

    # ss が範囲外の場合の対処 (オプションだが安全のため)
    # 元のコードは範囲外でも外挿してしまうが、それに従う。

    while i - ilow > 1:
        imid = (i + ilow) // 2
        if ss < s[imid]:
            i = imid
        else:
            ilow = imid

    return i


def inter(x0, xp0, y0, yp0, s0, n0, sle0,
          x1, xp1, y1, yp1, s1, n1, sle1,
          frac):
    """
    2つの翼型を正規化されたスプラインパラメータに基づいて補間（混合）する。
    x0, xp0, y0, yp0, s0: 翼型0の座標とスプライン微係数、パラメータ
    n0: 翼型0の点数
    sle0: 翼型0の前縁パラメータ値
    x1, xp1, y1, yp1, s1: 翼型1の座標とスプライン微係数、パラメータ
    n1: 翼型1の点数
    sle1: 翼型1の前縁パラメータ値
    x, y: 補間結果の座標配列（事前にサイズ n に確保されていること）
    n: 補間結果の点数（翼型0と同じ）
    """

    # 混合後の点数は翼型0と同じにする
    n = n0

    xb_out = np.zeros(n, dtype=np.float64)
    yb_out = np.zeros(n, dtype=np.float64)

    f0 = 1.0 - frac
    f1 = frac

    # --- 上面 (Top side) のパラメータ増分 ---
    # C++: s0[1] -> Python: s0[0] (始点)
    tops0 = s0[0] - sle0
    tops1 = s1[0] - sle1

    # --- 下面 (Bottom side) のパラメータ増分 ---
    # C++: s0[n0] -> Python: s0[n0-1] (終点)
    bots0 = s0[n0-1] - sle0
    bots1 = s1[n1-1] - sle1

    for i in range(n):
        # --- 正規化されたパラメータ sn を計算 ---
        if s0[i] < sle0:
            sn = (s0[i] - sle0) / tops0  # 上面
        else:
            sn = (s0[i] - sle0) / bots0  # 下面

        # --- 実際のパラメータ st0, st1 を設定 ---
        st0 = s0[i]
        if st0 < sle0:
            st1 = sle1 + tops1 * sn
        else:
            st1 = sle1 + bots1 * sn

        # --- 補間された座標を計算 ---
        # seval は 0-indexed の配列を受け取るように修正済みと仮定
        xb_out[i] = f0 * seval(st0, x0, xp0, s0) + \
            f1 * seval(st1, x1, xp1, s1)
        yb_out[i] = f0 * seval(st0, y0, yp0, s0) + \
            f1 * seval(st1, y1, yp1, s1)

    return xb_out, yb_out
