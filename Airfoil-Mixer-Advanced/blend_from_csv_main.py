import subprocess
import os
import datetime
import csv
import XFoil
import DatIO
import numpy as np
import sys
import traceback


def run_interpolate(file1, file2, fraction, output_file):
    """XFOILのPythonラッパーを使って翼型混合を実行する。"""
    try:
        x1, y1 = DatIO.input(file1)
        x2, y2 = DatIO.input(file2)
        # print(f"Loaded airfoil files: '{file1}' and '{file2}'")  # Debug print
    except Exception as e:
        return False, f"翼型ファイル読み込みエラー: {e}"

    try:
        x_out, y_out = XFoil.interpolate(x1, y1, x2, y2, fraction)
    except Exception as e:
        detailed_error_info = traceback.format_exc()
        return False, f"XFOILラッパー実行エラー:\n{detailed_error_info}"

    try:
        header = f"Blended Airfoil: {os.path.basename(file1)} + {os.path.basename(file2)} at {fraction*100:.2f}%"
        DatIO.output(output_file, x_out, y_out, header)
        return True, ""
    except Exception as e:
        return False, f"翼型ファイル保存エラー: {e}"


def main():
    """メインの処理"""
    print("--- 翼型一括混合プログラム (CSV読み込み版) ---")

    try:
        # デバッグ用: カレントディレクトリとファイル一覧を表示
        print("現在のカレントディレクトリ:", os.getcwd())
        # 期待するファイルが本当にそこにあるか確認
        print("ファイル一覧:", os.listdir(os.getcwd()))

        # --- ファイル入力 ---
        file1 = input("1. ベース翼型のファイル名を入力してください (例: naca0012.dat): ").strip()
        if not os.path.exists(file1):
            print(f"エラー: ファイル '{file1}' が見つかりません。")
            return

        file2 = input("2. 混合する翼型のファイル名を入力してください (例: naca2412.dat): ").strip()
        if not os.path.exists(file2):
            print(f"エラー: ファイル '{file2}' が見つかりません。")
            return

        csv_file = input(
            "3. 混合率が書かれたCSVファイル名を入力してください (例: ratios.csv): ").strip()
        if not os.path.exists(csv_file):
            print(f"エラー: ファイル '{csv_file}' が見つかりません。")
            return

        # --- CSV読み込みと処理（BOM付きUTF-8ファイルに対応）---
        try:
            # BOMを自動的に処理する 'utf-8-sig' で読み込みを試みる
            with open(csv_file, mode='r', encoding='utf-8-sig') as f:
                reader = csv.reader(f)  # CSVリーダーを使用
                ratios_to_process = [row[0] for row in reader if row]  # 空行を除外
        except UnicodeDecodeError:
            # UTF-8で失敗した場合、Shift-JIS(cp932)で再試行
            print(f"INFO: UTF-8での読み込みに失敗したため、Shift-JIS (cp932) で再試行します。")
            with open(csv_file, mode='r', encoding='cp932') as f:
                reader = csv.reader(f)
                ratios_to_process = [row[0] for row in reader if row]

        print(f"\n{len(ratios_to_process)}件の混合率を処理します...")

        # --- ★ ここから変更 ★ ---
        # 1. 現在時刻を取得 (YYYYMMDD-HHMMSS)
        now = datetime.datetime.now()
        time_str = now.strftime("%Y%m%d-%H%M%S")

        # 2. ベースファイル名を取得 (拡張子なし)
        base1 = os.path.splitext(os.path.basename(file1))[0]
        base2 = os.path.splitext(os.path.basename(file2))[0]

        # 3. 出力ディレクトリ名を構築
        output_dir_name = f"{time_str}_{base1}-{base2}"

        # 4. ディレクトリを作成 (存在していてもエラーにしない)
        os.makedirs(output_dir_name, exist_ok=True)
        print(f"出力ディレクトリを作成しました: '{output_dir_name}'")
        # --- ★ ここまで変更 ★ ---

        success_count = 0
        for i, ratio_str in enumerate(ratios_to_process):  # インデックス付きでループ
            try:
                ratio_percent = float(ratio_str)  # パーセント表記を想定
                fraction = ratio_percent / 100.0  # 0〜1の範囲に変換

                # --- ★ ここから変更 ★ ---
                # 5. 出力ファイル名とフルパスを定義
                filename = f"{ratio_percent:.2f}.dat"
                # os.path.joinでディレクトリパスとファイル名を結合
                output_file = os.path.join(output_dir_name, filename)
                # --- ★ ここまで変更 ★ ---

                print(
                    f"[{i+1}/{len(ratios_to_process)}] 混合率 {ratio_percent:.2f}% -> '{output_file}'", end='')

                success, message = run_interpolate(
                    file1, file2, fraction, output_file)  # XFOILラッパー関数を使用

                if success:
                    print("  -> 成功")
                    success_count += 1
                else:
                    print(f"  -> 失敗: {message}")

            except ValueError:
                print(f"  -> スキップ: '{ratio_str}' は不正な数値です。")
            except Exception as e:
                print(f"  -> 予期せぬエラー: {e}")

        print(
            f"\n✅ 処理完了: {len(ratios_to_process)}件中、{success_count}件の翼型ファイルを生成しました。")

    except Exception as e:
        print(f"プログラムの実行中にエラーが発生しました: {e}")


if __name__ == "__main__":
    main()
