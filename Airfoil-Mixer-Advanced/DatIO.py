import numpy as np
import sys


def input(file_path):
    """
    翼型DATファイルを読み込み、NumPy配列（Nx2）として返す。
    ヘッダー（1行目）は自動的にスキップされる。

    Args:
        file_path (str): 読み込むDATファイルのパス

    Returns:
        numpy.ndarray: 座標データ (N行2列)

        str: 1行目のヘッダー文字列（読み捨て）
    """
    try:
        # 1行目（ヘッダー）を別に読み込む
        # with open(file_path, 'r', encoding='utf-8') as f:
        #     header = f.readline().strip()

        # 2行目以降の数値データをNumPyで読み込む (skiprows=1)
        # もし1行目を読み飛ばすだけでよければ、np.loadtxt(file_path, skiprows=1)だけでOK
        data = np.loadtxt(file_path, skiprows=1)

        x = np.array(data[:, 0], dtype=np.float64)
        y = np.array(data[:, 1], dtype=np.float64)

        return x, y

    except FileNotFoundError:
        print(f"エラー: ファイル '{file_path}' が見つかりません。", file=sys.stderr)
        return None, None
    except Exception as e:
        print(f"エラー: ファイル読み込み中に問題が発生しました - {e}", file=sys.stderr)
        return None, None


def output(file_path, x, y, header=""):
    """
    NumPy配列（Nx2）を翼型DATファイルとして保存する。
    ヘッダー（1行目）を指定できる。

    Args:
        file_path (str): 保存するDATファイルのパス
        data (numpy.ndarray): 座標データ (N行2列)
        header (str): 1行目のヘッダー文字列
    """
    data = np.column_stack((x, y))

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            # ヘッダーを書き込む
            if header:
                f.write(header + '\n')
            else:
                f.write("Airfoil DAT file\n")  # デフォルトヘッダー

            # 座標データを書き込む
            np.savetxt(f, data, fmt=' %.7f     %.7f')

    except Exception as e:
        print(f"エラー: ファイル保存中に問題が発生しました - {e}", file=sys.stderr)
