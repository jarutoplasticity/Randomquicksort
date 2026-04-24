import argparse
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional


StepCallback = Callable[[str, Dict[str, Any]], None]


def las_vegas_single_try(
    n: int,
    rng: random.Random,
    attempt: int,
    on_step: Optional[StepCallback] = None,
) -> Optional[List[int]]:
    """Try to build one N-Queens solution using random safe choices per row.

    Returns a complete solution (column index per row) when successful,
    otherwise returns None if the attempt gets stuck.
    """
    queens: List[int] = []
    used_cols = set()
    used_diag1 = set()  # row - col
    used_diag2 = set()  # row + col

    for row in range(n):
        safe_cols = [
            col
            for col in range(n)
            if col not in used_cols
            and (row - col) not in used_diag1
            and (row + col) not in used_diag2
        ]

        if on_step is not None:
            on_step(
                "row_start",
                {
                    "attempt": attempt,
                    "n": n,
                    "row": row,
                    "queens": queens.copy(),
                    "safe_cols": safe_cols.copy(),
                },
            )

        if not safe_cols:
            if on_step is not None:
                on_step(
                    "dead_end",
                    {
                        "attempt": attempt,
                        "n": n,
                        "row": row,
                        "queens": queens.copy(),
                    },
                )
            return None

        col = rng.choice(safe_cols)
        queens.append(col)
        used_cols.add(col)
        used_diag1.add(row - col)
        used_diag2.add(row + col)

        if on_step is not None:
            on_step(
                "row_placed",
                {
                    "attempt": attempt,
                    "n": n,
                    "row": row,
                    "col": col,
                    "queens": queens.copy(),
                },
            )

    if on_step is not None:
        on_step(
            "attempt_success",
            {
                "attempt": attempt,
                "n": n,
                "queens": queens.copy(),
            },
        )

    return queens


def solve_n_queens_las_vegas(
    n: int,
    max_restarts: int = 10000,
    seed: Optional[int] = None,
    on_step: Optional[StepCallback] = None,
) -> Optional[tuple[List[int], int]]:
    """Repeatedly run Las Vegas attempts until a solution is found or limit is reached."""
    if n < 1:
        raise ValueError("n must be at least 1")

    rng = random.Random(seed)

    for attempt in range(1, max_restarts + 1):
        if on_step is not None:
            on_step("attempt_start", {"attempt": attempt, "n": n})

        solution = las_vegas_single_try(n, rng, attempt=attempt, on_step=on_step)
        if solution is not None:
            return solution, attempt

    if on_step is not None:
        on_step("search_failed", {"n": n, "max_restarts": max_restarts})

    return None


def is_valid_solution(queens: List[int]) -> bool:
    """Verify the N-Queens constraints for a solution."""
    n = len(queens)
    for i in range(n):
        for j in range(i + 1, n):
            same_col = queens[i] == queens[j]
            same_diag = abs(i - j) == abs(queens[i] - queens[j])
            if same_col or same_diag:
                return False
    return True


def board_to_string(queens: List[int]) -> str:
    """Render the board using Q and . characters."""
    n = len(queens)
    rows = []
    for row in range(n):
        line = ["."] * n
        line[queens[row]] = "Q"
        rows.append(" ".join(line))
    return "\n".join(rows)


def partial_board_to_string(
    n: int,
    queens: List[int],
    current_row: Optional[int] = None,
    safe_cols: Optional[List[int]] = None,
) -> str:
    """Render a partial board. Safe positions in current row are shown as *."""
    safe_set = set(safe_cols or [])
    rows = []

    for row in range(n):
        line = ["."] * n
        if row < len(queens):
            line[queens[row]] = "Q"
        elif current_row is not None and row == current_row and safe_cols is not None:
            for col in safe_set:
                line[col] = "*"
        rows.append(" ".join(line))

    return "\n".join(rows)


def make_visualizer(delay: float, clear_screen: bool) -> StepCallback:
    """Create a callback that prints every Las Vegas step."""

    def render(event: str, data: Dict[str, Any]) -> None:
        if clear_screen:
            os.system("cls" if os.name == "nt" else "clear")

        if event == "attempt_start":
            print(f"=== Attempt {data['attempt']} ===")
            print("Starting new random construction...\n")

        elif event == "row_start":
            print(f"Attempt {data['attempt']} | Row {data['row'] + 1}/{data['n']}")
            print(f"Safe columns: {data['safe_cols']}")
            print(partial_board_to_string(data["n"], data["queens"], data["row"], data["safe_cols"]))

        elif event == "row_placed":
            print(
                f"Attempt {data['attempt']} | Placed Q at row {data['row'] + 1}, col {data['col'] + 1}"
            )
            print(partial_board_to_string(data["n"], data["queens"]))

        elif event == "dead_end":
            print(
                f"Attempt {data['attempt']} | Dead end at row {data['row'] + 1} -> restart"
            )
            print(partial_board_to_string(data["n"], data["queens"]))

        elif event == "attempt_success":
            print(f"Attempt {data['attempt']} | Success!")
            print(partial_board_to_string(data["n"], data["queens"]))

        elif event == "search_failed":
            print(
                f"No solution found for n={data['n']} within {data['max_restarts']} restarts"
            )

        time.sleep(delay)

    return render


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Las Vegas algorithm application: N-Queens solver"
    )
    parser.add_argument("-n", type=int, default=8, help="Board size (default: 8)")
    parser.add_argument(
        "-r",
        "--restarts",
        type=int,
        default=10000,
        help="Maximum random restarts (default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible runs",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show step-by-step visualization of every attempt and row",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Delay in seconds between visualization frames (default: 0.25)",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not clear the terminal between visualization frames",
    )

    args = parser.parse_args()

    on_step = None
    if args.visualize:
        on_step = make_visualizer(delay=max(args.delay, 0.0), clear_screen=not args.no_clear)

    start = time.perf_counter()
    result = solve_n_queens_las_vegas(
        args.n,
        max_restarts=args.restarts,
        seed=args.seed,
        on_step=on_step,
    )
    elapsed = time.perf_counter() - start

    if result is None:
        print(f"No solution found for n={args.n} within {args.restarts} restarts.")
        return

    solution, attempts = result
    valid = is_valid_solution(solution)

    print(f"Found solution for n={args.n} in {attempts} attempt(s)")
    print(f"Valid solution: {valid}")
    print(f"Time: {elapsed:.6f} seconds")
    print("\nBoard:")
    print(board_to_string(solution))


if __name__ == "__main__":
    main()
