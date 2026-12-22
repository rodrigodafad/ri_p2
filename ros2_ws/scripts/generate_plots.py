#!/usr/bin/env python3
"""Tables (Markdown and LaTeX) and figures from the matches saved by the referee.

The text of the tables and figures is in Spanish, like the report they are made for.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use('Agg')            # without window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GROUP_FIELDS = ('sim_mode', 'world', 'teams', 'localization', 'seeker_brain', 'hider_brain')
DPI = 150
LABEL_ROTATION = 22
POLICE_COLOR = '#2b6cb0'
THIEF_COLOR = '#c53030'
TIME_COLOR = '#dd6b20'
COVERAGE_COLOR = '#2f855a'
RECOVERY_COLOR = '#805ad5'
ENTROPY_SAMPLES = 50             # points of each mean entropy curve

HEADER = ['Modo', 'Mapa', 'Equipos', 'Policía vs Ladrón', 'Loc.', 'N', 'Captura (%)',
          'T. captura (s)', 'Dist. pol. (m)', 'Dist. lad. (m)', 'Recup. Nav2', 'Cobertura (%)']
N_TEXT_COLUMNS = 5               # the first ones; the rest are numbers


def load_matches(directory: str) -> tuple[list[dict], list[dict]]:
    '''
    Read the results of a folder.

    Parameters:
    ------------------
    directory: folder with matches.csv and the match_*.json files.

    Return:
    -----------
    (rows of the CSV, content of the JSON files).
    '''
    with open(os.path.join(directory, 'matches.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    details = []
    for path in sorted(glob.glob(os.path.join(directory, 'match_*.json'))):
        with open(path, encoding='utf-8') as f:
            details.append(json.load(f))
    return rows, details


def label_of(match: dict) -> str:
    '''
    Short text that identifies the configuration of a match.

    Parameters:
    ------------------
    match: match or group of matches.

    Return:
    -----------
    Text for the axes and legends.
    '''
    world = match['world'].replace('arena_', '')
    label = (f'{match["sim_mode"]} | {world} | {match["teams"]} | '
             f'{match["seeker_brain"]} vs {match["hider_brain"]}')
    return label if match['localization'] == 'ground_truth' else f'{label} (AMCL)'


def summarize(rows: list[dict]) -> list[dict]:
    '''
    Mean and deviation of the metrics of each configuration.

    Parameters:
    ------------------
    rows: matches, as read from the CSV.

    Return:
    -----------
    One dictionary per configuration. Each metric is a pair (mean, deviation), and
    capture_time is None if there are no captures.
    '''
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in GROUP_FIELDS)].append(row)

    summary = []
    for key, matches in sorted(groups.items()):
        group = dict(zip(GROUP_FIELDS, key))
        for name, field in (('time', 'search_time_s'),
                            ('seeker_distance', 'seeker_mean_distance_m'),
                            ('hider_distance', 'hider_mean_distance_m'),
                            ('coverage', 'seeker_coverage_pct'),
                            ('recoveries', 'nav2_recoveries_total')):
            values = [float(m[field]) for m in matches]
            group[name] = (float(np.mean(values)), float(np.std(values)))
        times = [float(m['search_time_s']) for m in matches if m['winner'] == 'seeker']
        group['capture_time'] = (float(np.mean(times)), float(np.std(times))) if times else None
        group['capture_rate'] = 100.0 * len(times) / len(matches)
        group['n'] = len(matches)
        group['label'] = label_of(group)
        summary.append(group)
    return summary


def table_cells(group: dict) -> list[str]:
    '''
    Cells of the row of a configuration, in the order of HEADER.

    Parameters:
    ------------------
    group: configuration, as given by summarize.

    Return:
    -----------
    List of texts.
    '''
    time = group['capture_time']
    return [group['sim_mode'], group['world'], group['teams'],
            f'{group["seeker_brain"]} vs {group["hider_brain"]}', group['localization'],
            str(group['n']), f'{group["capture_rate"]:.1f}',
            f'{time[0]:.1f} ± {time[1]:.1f}' if time else '-',
            f'{group["seeker_distance"][0]:.2f}', f'{group["hider_distance"][0]:.2f}',
            f'{group["recoveries"][0]:.1f}', f'{group["coverage"][0]:.1f}']


def write_tables(summary: list[dict], output_dir: str) -> tuple[str, str]:
    '''
    Write the summary as a Markdown table and as a LaTeX one.

    Parameters:
    ------------------
    summary: configurations, as given by summarize.
    output_dir: folder to write them in.

    Return:
    -----------
    Paths to the .md and .tex files.
    '''
    rows = [table_cells(group) for group in summary]
    n_numbers = len(HEADER) - N_TEXT_COLUMNS
    md = ['| ' + ' | '.join(cells) + ' |' for cells in [HEADER, *rows]]
    md.insert(1, '|' + '---|' * N_TEXT_COLUMNS + '---:|' * n_numbers)

    tex = [' & '.join(cells) + r' \\' for cells in [HEADER, *rows]]
    tex = [line.replace('_', r'\_').replace('%', r'\%').replace('±', r'$\pm$') for line in tex]
    tex.insert(1, r'\hline')
    columns = 'l' * N_TEXT_COLUMNS + 'r' * n_numbers
    tex = [rf'\begin{{tabular}}{{{columns}}}', r'\hline', *tex, r'\hline', r'\end{tabular}']

    md_path = os.path.join(output_dir, 'summary.md')
    tex_path = os.path.join(output_dir, 'summary.tex')
    for path, lines in ((md_path, md), (tex_path, tex)):
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    return md_path, tex_path


def draw_bars(ax: plt.Axes, labels: list[str], series: list[tuple], title: str) -> None:
    '''
    Draw one or more groups of bars.

    Parameters:
    ------------------
    ax: axes to draw in.
    labels: text under each group of bars.
    series: list of (values, deviations or None, color, name or None).
    title: title of the axes.

    Return:
    -----------
    None.
    '''
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for i, (values, deviations, color, name) in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, yerr=deviations,
               capsize=3, color=color, label=name)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=LABEL_ROTATION, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    if series[0][3]:
        ax.legend(fontsize=8)


def save_figure(fig: plt.Figure, output_dir: str, name: str) -> str:
    '''
    Save a figure and close it.

    Parameters:
    ------------------
    fig: figure to save.
    output_dir: folder to save it in.
    name: name of the file, without extension.

    Return:
    -----------
    Path to the PNG file.
    '''
    path = os.path.join(output_dir, f'{name}.png')
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_captures(groups: list[dict], output_dir: str, name: str) -> str:
    '''
    Capture rate and mean time of some configurations.

    Parameters:
    ------------------
    groups: configurations, as given by summarize.
    output_dir: folder to save the figure in.
    name: name of the file, without extension.

    Return:
    -----------
    Path to the PNG file.
    '''
    labels = [g['label'] for g in groups]
    times = [g['capture_time'] or g['time'] for g in groups]
    fig, (left, right) = plt.subplots(1, 2, figsize=(max(10, 1.5 * len(groups) + 4), 4.8))
    draw_bars(left, labels, [([g['capture_rate'] for g in groups], None, POLICE_COLOR, None)],
              'Capturas (%)')
    draw_bars(right, labels, [([t[0] for t in times], [t[1] for t in times], TIME_COLOR, None)],
              'Tiempo hasta la captura o el final (s)')
    return save_figure(fig, output_dir, name)


def plot_distances(groups: list[dict], output_dir: str) -> str:
    '''
    Distance covered by each team.

    Parameters:
    ------------------
    groups: configurations, as given by summarize.
    output_dir: folder to save the figure in.

    Return:
    -----------
    Path to the PNG file.
    '''
    fig, ax = plt.subplots(figsize=(max(9, 1.2 * len(groups) + 3), 4.8))
    draw_bars(ax, [g['label'] for g in groups],
              [([g[field][0] for g in groups], [g[field][1] for g in groups], color, name)
               for field, color, name in (('seeker_distance', POLICE_COLOR, 'Policía'),
                                          ('hider_distance', THIEF_COLOR, 'Ladrón'))],
              'Distancia media por robot (m)')
    return save_figure(fig, output_dir, 'distances')


def plot_navigation(groups: list[dict], output_dir: str) -> str:
    '''
    Share of the map visited by the police and recoveries of Nav2.

    Parameters:
    ------------------
    groups: configurations, as given by summarize.
    output_dir: folder to save the figure in.

    Return:
    -----------
    Path to the PNG file.
    '''
    labels = [g['label'] for g in groups]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    draw_bars(left, labels, [([g['coverage'][0] for g in groups], None, COVERAGE_COLOR, None)],
              'Celdas visitadas por la policía (%)')
    draw_bars(right, labels,
              [([g['recoveries'][0] for g in groups], None, RECOVERY_COLOR, None)],
              'Recuperaciones de Nav2')
    return save_figure(fig, output_dir, 'navigation')


def plot_entropy(details: list[dict], output_dir: str) -> str | None:
    '''
    Mean entropy of the police over the time of the search.

    Parameters:
    ------------------
    details: content of the JSON files.
    output_dir: folder to save the figure in.

    Return:
    -----------
    Path to the PNG file, or None if no match has entropy.
    '''
    curves = defaultdict(list)
    for match in details:
        if match['entropy_series']:
            curves[label_of(match)].append(
                [(sample['t_s'], sample['seeker_entropy']) for sample in match['entropy_series']])
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, matches in sorted(curves.items()):
        times = np.linspace(0.0, max(m[-1][0] for m in matches), ENTROPY_SAMPLES)
        ax.plot(times, np.mean([np.interp(times, *zip(*m)) for m in matches], axis=0),
                label=label)
    ax.set_xlabel('Tiempo de búsqueda (s)')
    ax.set_ylabel('Entropía (bits)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return save_figure(fig, output_dir, 'entropy')


def generate_report(input_dir: str, output_dir: str = '') -> dict:
    '''
    Write the tables and figures of a folder of results.

    Parameters:
    ------------------
    input_dir: folder with matches.csv and the match_*.json files.
    output_dir: folder to write in ('' = <input_dir>/report).

    Return:
    -----------
    Dictionary with the summary and the paths (md, tex and pngs).
    '''
    output_dir = output_dir or os.path.join(input_dir, 'report')
    os.makedirs(output_dir, exist_ok=True)
    rows, details = load_matches(input_dir)
    summary = summarize(rows)
    md, tex = write_tables(summary, output_dir)
    pngs = [plot_captures(summary, output_dir, 'captures'),
            plot_distances(summary, output_dir), plot_navigation(summary, output_dir)]
    only_rl = [g for g in summary if g['seeker_brain'] == g['hider_brain'] == 'rl']
    if len(only_rl) > 1:
        pngs.append(plot_captures(only_rl, output_dir, 'rl_teams_and_maps'))
    entropy = plot_entropy(details, output_dir)
    if entropy:
        pngs.append(entropy)
    return {'summary': summary, 'md': md, 'tex': tex, 'pngs': pngs}


def main() -> None:
    '''
    Read the arguments and write the report.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    workspace = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description='Tables and figures of the matches.')
    parser.add_argument('--input', default=os.path.join(workspace, 'resultados'),
                        help='folder with matches.csv and match_*.json')
    parser.add_argument('--output', default='', help='by default, <input>/report')
    args = parser.parse_args()
    report = generate_report(args.input, args.output)
    for path in (report['md'], report['tex'], *report['pngs']):
        print(path)


if __name__ == '__main__':
    main()
