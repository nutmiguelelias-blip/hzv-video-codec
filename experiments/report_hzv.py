"""Render recorded results; never invent missing comparisons or extrapolate RD."""
import argparse
import csv
import gzip
import json
import os
import shutil
import statistics
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('results',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--copy-results',type=Path,help='Explicit JSON from benchmark_copy.py')
    args=ap.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    rows=json.loads((args.results/'results.json').read_text())
    summary=json.loads((args.results/'summary.json').read_text())
    env=json.loads((args.results/'environment.json').read_text())
    manifest=json.loads((args.results/'manifest.json').read_text())
    for name in ['summary.json','environment.json','manifest.json']:
        shutil.copy2(args.results/name,args.output/name)
    with (args.output/'results.json.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as z:
            z.write((args.results/'results.json').read_bytes())
    (args.output/'results.json').unlink(missing_ok=True)
    lookup={(r['clip'],r['mode'],r['q'],r['variant']):r for r in rows}
    def med(r,k='encode'): return statistics.median(t[k]['seconds'] for t in r['timings'])
    fields=['clip','split','family','mode','q','variant','file_bytes','psnr_y','ssim_y','carta_correct','carta_wrong','carta_unread','carta_total','encode_s','decode_s','encode_rss_bytes','sha256']
    with (args.output/'clips.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for r in rows:
            t=r['metrics']['carta']['totals']
            line={k:r[k] for k in ['clip','split','family','mode','q','variant','file_bytes','sha256']}
            line.update(psnr_y=r['metrics']['psnr_y'],ssim_y=r['metrics']['ssim_y_mean'],
                carta_correct=t['correct'],carta_wrong=t['wrong'],carta_unread=t['unread'],carta_total=t['total'],
                encode_s=med(r),decode_s=med(r,'decode'),encode_rss_bytes=statistics.median(x['encode']['max_rss_bytes'] for x in r['timings']))
            w.writerow(line)
    tests=json.loads((Path(__file__).resolve().parents[1]/'portable/build-experiment-check/results.json').read_text())
    shutil.copy2(Path(__file__).resolve().parents[1]/'portable/build-experiment-check/results.json',args.output/'encoder-correctness.json')
    exam=[r for r in rows if r['split']=='exam']
    bdl=[r for r in summary['bd_rate'] if r['clip'].startswith('exam_') and r['variant']=='rd']
    good=[r['percent'] for r in bdl if r['status']=='ok']
    lr=[r for r in exam if r['mode']=='l20' and r['variant']=='rice']
    base_bytes=sum(lookup[(r['clip'],'l20',0,'baseline')]['file_bytes'] for r in lr)
    rice_bytes=sum(r['file_bytes'] for r in lr)
    rice_delta=100*(rice_bytes/base_bytes-1)
    rd_t=[med(r)/med(lookup[(r['clip'],'v20',r['q'],'baseline')])-1 for r in exam if r['mode']=='v20' and r['variant']=='rd']
    rice_t=[med(r)/med(lookup[(r['clip'],'l20',0,'baseline')])-1 for r in lr]
    copy_t=[med(r)/med(lookup[(r['clip'],'v20',r['q'],'baseline')])-1 for r in exam if r['mode']=='v20' and r['variant']=='copy']
    lines=['# Resultados de integración HZV + Forge + Carta','',
      'Mediciones nuevas sobre el núcleo portátil C99 y un corpus procedural controlado. No son resultados de CUDA ni una comparación general de vídeo natural.','',
      '## Resultados principales en los clips de examen','',
      '| Experimento | Tamaño/calidad | Cambio de tiempo de codificación |','|---|---|---|',
      f'| Rice por coste real | {rice_delta:+.4f}% bytes agregados; {base_bytes:,} → {rice_bytes:,} B; reconstrucción exacta | {100*statistics.median(rice_t):+.2f}% mediana de razones por clip |',
      f'| RD contextual | {statistics.mean(good):+.3f}% BD-rate medio entre {len(good)} clips comparables; negativo es ahorro | {100*statistics.median(rd_t):+.2f}% mediana por clip/punto |' if good else '| RD contextual | Sin curvas comparables | Sin conclusión |',
      f'| Menos copias | Archivos idénticos al baseline | {100*statistics.median(copy_t):+.2f}% mediana por clip/punto; no implica aceleración robusta |','',
      'Los porcentajes de tiempo positivos indican más tiempo. Son procesos CLI cortos, incluidos inicio e I/O; diferencias pequeñas pueden ser ruido. El promedio BD asigna igual peso a cada clip, no a cada fotograma.','',
      '## Curvas de examen, por clip','',
      '| Clip | BD-rate RD frente a base | Intervalo PSNR común |','|---|---:|---|']
    for r in bdl:
        lines.append(f'| {r["clip"]} | {r["percent"]:+.3f}% | {r["psnr_interval"][0]:.2f}–{r["psnr_interval"][1]:.2f} dB |' if r['status']=='ok' else f'| {r["clip"]} | No comparable | {r["reason"]} |')
    lines += ['', '![Curvas de examen](curves.png)','',
      'Los puntos x264 son una referencia externa con preset medium y GOP/B-frames predeterminados. HZV usa GOP=4. No son perfiles igualados de latencia; los tiempos cortos están dominados en parte por arranque. FFV1 se compara solo en modo sin pérdida.','',
      '## Qué quedó integrado y corregido','',
      '- Evaluador Forge y lector/calificador Carta reales, con commits, hashes y licencias conservadas. El adaptador usa posiciones de parches conocidas y targets separados para desarrollo/examen.',
      '- Compilación estricta GCC sin desactivar advertencias; comprobaciones de tamaño para 32 bits preservadas.',
      '- CI ya no captura su propia aserción de rechazo de corrupción: exige el error CRC esperado.',
      '- Y4M conserva la tasa de cuadros de origen; 24/1 y 30000/1001 ya no se convierten silenciosamente a 30/1.',
      '- Tres opciones de encoder independientes, apagadas por defecto. No cambia la sintaxis de los archivos ni el decodificador.', '',
      '## Controles ejecutados','',
      f'- {tests["combinations"]} configuraciones: {tests["golden_decoder_checks"]} decodificaciones de vectores, {tests["encoded_cases"]} codificaciones y {tests["frame_rate_checks"]} controles de tasa de cuadros.',
      '- Salidas con flags decodificadas por el baseline. Modo L exige igualdad de muestras; copy exige identidad de archivo; Rice no puede aumentar el tamaño de los casos comprobados.',
      '- Los controles del banco cubren identidad, error conocido, claves invertidas, abstención y hashes de proveedores; BD-rate tiene controles analíticos de 0% y −20%, ausencia de solapamiento y curvas no monótonas.', '',
      '## Reproducibilidad y límites','',
      f'- Equipo/compilador: `{env["platform"]}`; `{env["compiler"]}`. Versiones, hashes de fuentes/binarios y comandos completos en environment.json/results.json.',
      f'- Corpus: {len(manifest["clips"])} clips, {manifest["clips"][0]["width"]}×{manifest["clips"][0]["height"]}, {manifest["clips"][0]["frames"]} cuadros por clip, {manifest["clips"][0]["fps"]} FPS; tres familias por split.',
      f'- {env["arguments"]["repeats"]} repeticiones medidas y una de calentamiento por configuración; orden aleatorio con semilla fija; evaluación fuera del cronómetro.',
      '- Corpus gris SDR con U/V neutros. No valida detalle cromático natural, HDR, cámara, voces ni música. Los cortes coinciden con frontera GOP y no evalúan el detector automático.',
      '- BD-rate: PCHIP de log(bytes) sobre PSNR pooled; cuatro puntos, solo intervalo compartido. Los puntos brutos están disponibles; diferencias pequeñas requieren más puntos y más clips [R8].',
      '- La velocidad de copias requiere una corrida dedicada más larga antes de activarla por rendimiento. Se eliminan seis bytes de copia por tile, no transferencias CUDA ni todas las copias del sistema.',
      '- Ninguna clave Carta se entrega al encoder. La clave solo genera el patrón y califica decisiones después de leerlo.', '',
      '## Fuentes y formulación','',
      'Investigación previa: [bibliografía comentada](../HZV-LEGO-RESEARCH.md), [BibTeX R1–R13](../references.bib). Formulación: [hipótesis y supuestos](../HYPOTHESES.md). Implementación: [contrato de flags](../../../portable/EXPERIMENTS.md). Datos nuevos: [CSV](clips.csv), [filas y comandos JSON comprimidos](results.json.gz), [resumen](summary.json), [entorno](environment.json), [corpus sellado](manifest.json).', '',
      'La herramienta específica Deep Research de ChatGPT no estaba disponible; se realizó investigación web/académica de fuentes primarias. El post de X solicitado posteriormente no pudo leerse y no se le atribuye ninguna hipótesis. Su integración queda pendiente de recibir el contenido.','']
    (args.output/'RESULTADOS.md').write_text('\n'.join(lines))
    copy_result=args.copy_results
    if copy_result is not None:
        dedicated=json.loads(copy_result.read_text())
        shutil.copy2(copy_result,args.output/'copy-results.json')
        with (args.output/'RESULTADOS.md').open('a') as report:
            report.write('\n## Verificación temporal adicional de copias\n\n')
            report.write('512×512, 24 cuadros, GOP=12, q=80; dos calentamientos y once pares medidos por clip, orden aleatorio. Archivos idénticos en todos los pares.\n\n')
            report.write('| Clip | Mediana del cambio de tiempo por par | Rango observado entre pares |\n|---|---:|---:|\n')
            for item in dedicated['summary']:
                report.write(f'| {item["clip"]} | {item["time_delta_percent"]:+.2f}% | {item["min_pair_percent"]:+.2f}% a {item["max_pair_percent"]:+.2f}% |\n')
            report.write('\nNo se demostró aceleración: las medianas fueron mayores y la variación entre pares fue apreciable. La igualdad de bytes sí quedó comprobada. [Datos completos](copy-results.json).\n\n')
            report.write('## Decisión\n\nMantener las tres opciones apagadas por defecto. Rice ofrece ahorro exacto pero marginal con coste de CPU; RD no demuestra mejora global y su delta es pequeño frente a las limitaciones de interpolación/corpus; la eliminación de copias no acelera estos ensayos. Las correcciones GCC/CI/FPS y el banco reproducible sí quedan aplicados.\n')
    os.environ.setdefault('MPLCONFIGDIR',str(args.results/'mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clips=sorted({r['clip'] for r in exam})
    fig,axes=plt.subplots(1,len(clips),figsize=(14,4.5))
    for ax,clip in zip(axes,clips):
        for v,label in [('baseline','HZV base'),('rd','HZV RD contextual'),('x264','x264 medium')]:
            pts=sorted([r for r in exam if r['clip']==clip and r['variant']==v and r['mode']=='v20'],key=lambda r:r['q'])
            if pts:
                ax.plot([r['file_bytes']*8*r['fps']/r['frames']/1e6 for r in pts],[r['metrics']['psnr_y'] for r in pts],marker='o',label=label)
        ax.set_title(clip);ax.set_xlabel('Mbps, archivo completo');ax.set_ylabel('PSNR Y pooled (dB)');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Corpus procedural gris · examen · perfiles externos de latencia distintos')
    fig.tight_layout();fig.savefig(args.output/'curves.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(rice_bytes_delta_percent=rice_delta,rd_bd_rate_mean=statistics.mean(good) if good else None,
         rice_time_delta_percent=100*statistics.median(rice_t),rd_time_delta_percent=100*statistics.median(rd_t),
         copy_time_delta_percent=100*statistics.median(copy_t)),indent=2))
    print(args.output/'RESULTADOS.md')

if __name__=='__main__': main()
