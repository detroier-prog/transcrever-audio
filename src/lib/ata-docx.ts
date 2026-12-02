import { clockStamp, ataSignatures, type AtaInfo, type AtaParagraph } from "./ata";

/**
 * The minutes as a Word document. Every [hh:mm:ss] is a link to the interactive minutes
 * (`htmlFileName#t=seconds`): with both files in the same folder, clicking a time opens the
 * recording at that exact second.
 */
export async function buildAtaDocx({
  info,
  opening,
  body,
  closing,
  htmlFileName,
}: {
  info: AtaInfo;
  opening: string;
  body: AtaParagraph[];
  closing: string;
  htmlFileName: string;
}): Promise<Blob> {
  const { AlignmentType, Document, ExternalHyperlink, Packer, Paragraph, TextRun } = await import("docx");

  const justified = (text: string) =>
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 }, children: [new TextRun(text)] });
  const blocks = (text: string) =>
    text
      .split(/\n\s*\n/)
      .map((p) => p.replace(/\s*\n\s*/g, " ").trim())
      .filter(Boolean)
      .map(justified);
  const stamp = (seconds: number) =>
    new ExternalHyperlink({
      link: `${htmlFileName}#t=${Math.floor(seconds)}`,
      children: [new TextRun({ text: `[${clockStamp(seconds)}]`, style: "Hyperlink", font: "Consolas", size: 18 })],
    });

  const children: InstanceType<typeof Paragraph>[] = [];
  if (info.organ.trim()) {
    children.push(
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: info.organ.trim().toUpperCase(), bold: true })],
      }),
    );
  }
  children.push(
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: info.process.trim() ? 60 : 240 },
      children: [new TextRun({ text: info.title.trim() || "ATA DE AUDIÊNCIA", bold: true, size: 28 })],
    }),
  );
  if (info.process.trim()) {
    children.push(
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun(info.process.trim())] }),
    );
  }
  children.push(...blocks(opening));

  for (const p of body) {
    const runs: (InstanceType<typeof TextRun> | InstanceType<typeof ExternalHyperlink>)[] = [];
    const first = p.pieces[0]?.seconds;
    if (first !== null && first !== undefined) runs.push(stamp(first), new TextRun(" "));
    if (p.speaker) runs.push(new TextRun({ text: `${p.speaker}: `, bold: true }));
    p.pieces.forEach((piece, k) => {
      if (k > 0 && piece.seconds !== null) runs.push(new TextRun(" "), stamp(piece.seconds), new TextRun(" "));
      else if (k > 0) runs.push(new TextRun(" "));
      runs.push(new TextRun(piece.text));
    });
    children.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 }, children: runs }));
  }

  children.push(...blocks(closing));

  for (const person of ataSignatures(info)) {
    children.push(
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { before: 720 },
        keepNext: true,
        children: [new TextRun("_____________________________________________")],
      }),
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [new TextRun({ text: person.name.trim(), bold: true })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun(person.role.trim())] }),
    );
  }

  children.push(
    new Paragraph({
      spacing: { before: 480 },
      children: [
        new TextRun({
          text:
            `Os horários entre colchetes indicam o momento de cada fala na gravação. ` +
            `Com o arquivo “${htmlFileName}” na mesma pasta deste documento, clique em um horário para ouvir o trecho.`,
          italics: true,
          size: 18,
          color: "555555",
        }),
      ],
    }),
  );

  const doc = new Document({
    creator: "Transcrever Áudio",
    title: info.title.trim() || "Ata de audiência",
    styles: {
      default: {
        document: { run: { font: "Times New Roman", size: 24 }, paragraph: { spacing: { line: 360 } } },
      },
    },
    sections: [
      {
        // A4 with 3 cm left/top and 2 cm right/bottom margins (ABNT).
        properties: {
          page: {
            size: { width: 11906, height: 16838 },
            margin: { top: 1701, left: 1701, right: 1134, bottom: 1134 },
          },
        },
        children,
      },
    ],
  });
  return Packer.toBlob(doc);
}
