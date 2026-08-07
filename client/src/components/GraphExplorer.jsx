import { useEffect, useRef } from "react";
import * as d3 from "d3";


export default function GraphExplorer({ data, onNodeClick }) {
  const containerRef = useRef(null);
  const tooltipRef = useRef(null);
  const clickRef = useRef(onNodeClick);
  clickRef.current = onNodeClick;

  useEffect(() => {
    if (!data) return;
    const container = containerRef.current;
    const width = container.clientWidth;
    const height = container.clientHeight;

    
    const focusId = data.drug.drugId;
    const nodes = [
      { id: focusId, name: data.drug.name, degree: data.drug.degree, focus: true },
      ...data.neighbors.map((n) => ({
        id: n.drugId,
        name: n.name,
        degree: n.degree,
        focus: false,
      })),
    ];
    const links = data.interactions.map((e) => ({
      source: e.sourceId,
      target: e.targetId,
      type: e.interactionType,
    }));

    const radius = d3
      .scaleSqrt()
      .domain([1, d3.max(nodes, (n) => n.degree) || 1])
      .range([5, 22]);

    const svg = d3
      .select(container)
      .select("svg")
      .attr("viewBox", [0, 0, width, height])
      .attr("width", width)
      .attr("height", height);
    svg.selectAll("*").remove();

    const zoomLayer = svg.append("g");
    svg.call(
      d3.zoom().scaleExtent([0.3, 4]).on("zoom", (event) => zoomLayer.attr("transform", event.transform))
    );

    const tooltip = d3.select(tooltipRef.current);
    const showTip = (html, event) => {
      const [x, y] = d3.pointer(event, container);
      tooltip.html(html).style("left", `${x + 14}px`).style("top", `${y + 14}px`).style("opacity", 1);
    };
    const hideTip = () => tooltip.style("opacity", 0);

    const link = zoomLayer
      .append("g")
      .attr("class", "links")
      .selectAll("line")
      .data(links)
      .join("line")
      .attr("class", "link")
      .on("mouseover", (event, d) =>
        showTip(`<strong>${d.source.name ?? d.source} ⟷ ${d.target.name ?? d.target}</strong><br/>${d.type}`, event)
      )
      .on("mousemove", (event, d) =>
        showTip(`<strong>${d.source.name ?? d.source} ⟷ ${d.target.name ?? d.target}</strong><br/>${d.type}`, event)
      )
      .on("mouseout", hideTip);

    const node = zoomLayer
      .append("g")
      .attr("class", "nodes")
      .selectAll("g")
      .data(nodes)
      .join("g")
      .attr("class", (d) => (d.focus ? "node focus" : "node"))
      .call(drag());

    node
      .append("circle")
      .attr("r", (d) => (d.focus ? radius(d.degree) + 4 : radius(d.degree)))
      .on("mouseover", (event, d) =>
        showTip(`<strong>${d.name}</strong><br/>${d.id} · ${d.degree.toLocaleString()} interactions`, event)
      )
      .on("mousemove", (event, d) =>
        showTip(`<strong>${d.name}</strong><br/>${d.id} · ${d.degree.toLocaleString()} interactions`, event)
      )
      .on("mouseout", hideTip)
      .on("click", (event, d) => {
        if (clickRef.current) clickRef.current({ drugId: d.id, name: d.name });
      });

    node
      .append("text")
      .attr("class", "node-label")
      .attr("dy", (d) => -(radius(d.degree) + 6))
      .text((d) => d.name);

    const simulation = d3
      .forceSimulation(nodes)
      .force("link", d3.forceLink(links).id((d) => d.id).distance(90))
      .force("charge", d3.forceManyBody().strength(-220))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("collide", d3.forceCollide().radius((d) => radius(d.degree) + 10))
      .on("tick", () => {
        link
          .attr("x1", (d) => d.source.x)
          .attr("y1", (d) => d.source.y)
          .attr("x2", (d) => d.target.x)
          .attr("y2", (d) => d.target.y);
        node.attr("transform", (d) => `translate(${d.x},${d.y})`);
      });

    function drag() {
      return d3
        .drag()
        .on("start", (event, d) => {
          if (!event.active) simulation.alphaTarget(0.3).restart();
          d.fx = d.x;
          d.fy = d.y;
        })
        .on("drag", (event, d) => {
          d.fx = event.x;
          d.fy = event.y;
        })
        .on("end", (event, d) => {
          if (!event.active) simulation.alphaTarget(0);
          d.fx = null;
          d.fy = null;
        });
    }

    return () => {
      simulation.stop();
      hideTip();
    };
  }, [data]);

  return (
    <div className="graph" ref={containerRef}>
      <svg />
      <div className="graph-tooltip" ref={tooltipRef} />
    </div>
  );
}
